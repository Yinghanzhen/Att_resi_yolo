"""Train PGR-Net on paired raw / manually-enhanced fish images."""

from __future__ import annotations

import csv
import json
import math
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

# Training files live in <project>/exp/train_pgr_net. Add both this folder
# (for dataset/losses) and <project>/src (for BAR and PGR-Net modules).
_HERE = Path(__file__).resolve().parent
_SRC_DIR = _HERE.parents[1] / "src"
for _path in (_HERE, _SRC_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from bar import BARConfig  # noqa: E402
from dataset import (  # noqa: E402
    PairedEnhancementDataset,
    bar_config_fingerprint,
    discover_pairs,
    precompute_bar_cache,
    split_pairs,
)
from losses import PGRLoss, ssim  # noqa: E402
from pgr_net.model import PGRConfig, PGRNet, count_parameters  # noqa: E402
from pgr_net.pipeline import reconstruct_tiled, resolve_device  # noqa: E402


@dataclass
class TrainConfig:
    """All settings for one PGR-Net training run.

    Paths may be passed as plain strings or ``Path`` objects. Only
    ``train_raw`` and ``train_ref`` need to be changed for a basic run; the
    remaining fields have sensible defaults.
    """

    # data
    train_raw: Path | str = _SRC_DIR.parent / "data/origin"
    train_ref: Path | str = _SRC_DIR.parent / "data/reference"
    val_raw: Path | str | None = None
    val_ref: Path | str | None = None
    val_ratio: float = 0.1
    cache_dir: Path | str | None = None
    rebuild_cache: bool = False

    # BAR base overrides; None means use the BARConfig default
    bar_kappa: float | None = None
    bar_target_brightness: float | None = None
    bar_strength: float | None = None

    # model / data loading
    base_width: int = 16
    residual_limit: float = 0.25
    crops_per_image: int = 1
    dropout: float = 0.0
    patch_size: int = 256
    batch_size: int = 4
    num_workers: int = 0

    # optimization
    epochs: int = 100
    lr: float = 2e-4
    weight_decay: float = 1e-4
    warmup_epochs: float = 3.0
    grad_clip: float = 1.0
    patience: int = 30
    amp: bool = False

    # loss
    charb_weight: float = 1.0
    ssim_weight: float = 0.2
    grad_weight: float = 0.1
    color_weight: float = 0.1
    lpips_weight: float = 0.0

    # runtime
    out_dir: Path | str = _SRC_DIR.parent / "runs/pgr_net"
    device: str = "auto"
    seed: int = 3407

    def __post_init__(self) -> None:
        for name in (
            "train_raw",
            "train_ref",
            "val_raw",
            "val_ref",
            "cache_dir",
            "out_dir",
        ):
            value = getattr(self, name)
            if value is not None and not isinstance(value, Path):
                setattr(self, name, Path(value))

        if (self.val_raw is None) != (self.val_ref is None):
            raise ValueError("val_raw and val_ref must be provided together")
        if self.epochs < 1:
            raise ValueError("epochs must be >= 1")
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if self.patch_size < 8:
            raise ValueError("patch_size must be >= 8")
        if self.num_workers < 0:
            raise ValueError("num_workers must be >= 0")
        if self.lr <= 0.0:
            raise ValueError("lr must be > 0")
        if self.weight_decay < 0.0:
            raise ValueError("weight_decay must be >= 0")
        if self.warmup_epochs < 0.0:
            raise ValueError("warmup_epochs must be >= 0")
        if self.grad_clip < 0.0:
            raise ValueError("grad_clip must be >= 0")
        if self.patience < 0:
            raise ValueError("patience must be >= 0 (0 disables early stopping)")
        if self.val_raw is None and not (0.0 < self.val_ratio < 1.0):
            raise ValueError("val_ratio must be in (0, 1) when no validation directories are given")
        if self.base_width < 1:
            raise ValueError("base_width must be >= 1")
        if not 0 <= self.residual_limit <= 1 or self.crops_per_image < 1:
            raise ValueError("invalid residual_limit or crops_per_image")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError("dropout must be in [0, 1)")
        if self.bar_kappa is not None and not (0.0 <= self.bar_kappa <= 1.0):
            raise ValueError("bar_kappa must be in [0, 1]")
        if self.bar_target_brightness is not None and not (
            0.0 < self.bar_target_brightness < 1.0
        ):
            raise ValueError("bar_target_brightness must be in (0, 1)")
        if self.bar_strength is not None and not (0.0 <= self.bar_strength <= 1.0):
            raise ValueError("bar_strength must be in [0, 1]")
        weights = (self.charb_weight, self.ssim_weight, self.grad_weight,
                   self.color_weight, self.lpips_weight)
        if not any(weights) or not all(math.isfinite(w) and w >= 0 for w in weights):
            raise ValueError("image loss weights must be finite, nonnegative and not all zero")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def _atomic_torch_save(payload: dict, path: Path) -> None:
    temp = path.with_name(path.name + ".tmp")
    torch.save(payload, temp)
    temp.replace(path)


def _make_grad_scaler(enabled: bool) -> Any:
    # torch.amp.GradScaler is the modern API; older PyTorch only has the CUDA one.
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler("cuda", enabled=enabled)
        except (TypeError, AttributeError):
            pass
    return torch.cuda.amp.GradScaler(enabled=enabled)


def _cuda_autocast():
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast("cuda", enabled=True)
    return torch.cuda.amp.autocast(enabled=True)


def save_checkpoint(
    path: Path,
    model: PGRNet,
    model_config: PGRConfig,
    bar_config: BARConfig,
    epoch: int,
    val_loss: float,
    val_psnr: float,
    val_ssim: float,
) -> None:
    _atomic_torch_save(
        {
            "format": "pgr_net_v2",
            "epoch": int(epoch),
            "val_loss": float(val_loss),
            "psnr": float(val_psnr),
            "ssim": float(val_ssim),
            "model_config": asdict(model_config),
            "bar_config": asdict(bar_config),
            "model_state": model.state_dict(),
        },
        path,
    )


def train_one_epoch(
    model: PGRNet,
    loader: DataLoader,
    criterion: PGRLoss,
    optimizer: torch.optim.Optimizer,
    base_lr: float,
    lr_lambda,
    steps_per_epoch: int,
    scaler: Any,
    device: torch.device,
    use_amp: bool,
    grad_clip: float,
    epoch: int,
) -> tuple[float, dict[str, float]]:
    model.train()
    total_loss = 0.0
    total_samples = 0
    sums: dict[str, float] = {}
    progress_every = max(1, len(loader) // 4)

    for step, batch in enumerate(loader, start=1):
        raw = batch["raw"].to(device=device, non_blocking=True)
        base = batch["base"].to(device=device, non_blocking=True)
        target = batch["target"].to(device=device, non_blocking=True)
        batch_size = raw.shape[0]

        # Manual LR update avoids LRScheduler warnings when GradScaler skips a
        # step after an FP16 overflow, and keeps the schedule explicit.
        global_step = (epoch - 1) * steps_per_epoch + (step - 1)
        current_lr = float(base_lr) * float(lr_lambda(global_step))
        for group in optimizer.param_groups:
            group["lr"] = current_lr

        optimizer.zero_grad(set_to_none=True)

        if use_amp:
            with _cuda_autocast():
                prediction = model.reconstruct(raw, base)
        else:
            prediction = model.reconstruct(raw, base)
        loss, components = criterion(prediction, target, return_components=True)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite image loss at epoch {epoch}, step {step}")
        if use_amp:
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip, error_if_nonfinite=True)
            optimizer.step()

        total_loss += float(components["total"]) * batch_size
        total_samples += batch_size
        for key, value in components.items():
            sums[key] = sums.get(key, 0.0) + float(value) * batch_size

        if step % progress_every == 0 or step == len(loader):
            print(
                f"  epoch {epoch:03d} | step {step:04d}/{len(loader):04d} | "
                f"loss={components['total']:.4f}",
                flush=True,
            )

    averages = {key: value / max(1, total_samples) for key, value in sums.items()}
    return total_loss / max(1, total_samples), averages


@torch.no_grad()
def evaluate(
    model: PGRNet | None,
    loader: DataLoader,
    criterion: PGRLoss,
    device: torch.device,
) -> tuple[float, float, float]:
    """Evaluate BAR (model=None) or PGR at native resolution with bounded GPU memory."""
    if model is not None:
        model.eval()
    total_loss = 0.0
    total_psnr = 0.0
    total_ssim = 0.0
    total_images = 0

    for batch in loader:
        base, target = batch["base"], batch["target"]
        prediction = base if model is None else reconstruct_tiled(model, batch["raw"], base)
        h, w = target.shape[-2:]
        # Split evenly to avoid very thin border tiles. Average local metrics by area.
        mse = 0.0
        for row in torch.arange(h).tensor_split(math.ceil(h / 512)):
            for col in torch.arange(w).tensor_split(math.ceil(w / 512)):
                roi = (..., slice(row[0], row[-1] + 1), slice(col[0], col[-1] + 1))
                pred = prediction[roi].to(device)
                ref = target[roi].to(device)
                fraction = pred.numel() / target.numel()
                loss, parts = criterion(pred, ref, return_components=True)
                score = 1 - parts["ssim_loss"] if "ssim_loss" in parts else float(ssim(pred, ref))
                total_loss += float(loss) * fraction
                total_ssim += score * fraction
                mse += float((pred - ref).square().mean()) * fraction
        total_psnr += -10 * math.log10(max(mse, 1e-12))
        total_images += 1

    denominator = max(1, total_images)
    return total_loss / denominator, total_psnr / denominator, total_ssim / denominator


def run_training(config: TrainConfig) -> int:
    """Run one complete training job configured by ``TrainConfig``."""

    args = config
    device = resolve_device(args.device)
    set_seed(args.seed)

    out_dir = args.out_dir
    bar_overrides: dict[str, float] = {}
    if args.bar_kappa is not None:
        bar_overrides["kappa"] = args.bar_kappa
    if args.bar_target_brightness is not None:
        bar_overrides["target_background_luminance"] = args.bar_target_brightness
    if args.bar_strength is not None:
        bar_overrides["blend_strength"] = args.bar_strength
    bar_config = BARConfig(**bar_overrides)
    cache_root = (
        Path(args.cache_dir) if args.cache_dir is not None else out_dir / "bar_cache"
    ) / f"bar_{bar_config_fingerprint(bar_config)}"

    all_train_pairs = discover_pairs(args.train_raw, args.train_ref)
    if args.train_ref.resolve() == (_SRC_DIR.parent / "data/enhance").resolve():
        raise ValueError("data/enhance 是 BAR 输出目录，请将独立精修图放在 data/reference")
    if args.val_raw is not None:
        train_pairs = all_train_pairs
        val_pairs = discover_pairs(args.val_raw, args.val_ref)
        split_message = "using explicit validation directories"
    else:
        train_pairs, val_pairs = split_pairs(all_train_pairs, args.val_ratio, args.seed)
        has_subdirectories = any(len(pair[2].parts) > 1 for pair in all_train_pairs)
        if has_subdirectories:
            split_message = "validation split from top-level sub-directories"
        else:
            split_message = (
                "validation split from an automatic file-level split; "
                "WARNING: adjacent video frames may leak between train and val"
            )

    if not train_pairs or not val_pairs:
        print("error: train or validation pair set is empty", file=sys.stderr)
        return 1

    overlap = {pair[0].resolve() for pair in train_pairs} & {
        pair[0].resolve() for pair in val_pairs
    }
    if overlap:
        raise ValueError(f"{len(overlap)} raw image(s) appear in both train and validation sets")

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"train pairs: {len(train_pairs)} | val pairs: {len(val_pairs)} | {split_message}")
    print(f"BAR base cache: {cache_root}")
    precompute_bar_cache(
        train_pairs, cache_root, "train", bar_config, rebuild=args.rebuild_cache, verbose=True
    )
    precompute_bar_cache(
        val_pairs, cache_root, "val", bar_config, rebuild=args.rebuild_cache, verbose=True
    )

    train_dataset = PairedEnhancementDataset(
        train_pairs,
        cache_root=cache_root,
        split="train",
        training=True,
        patch_size=args.patch_size,
        crops_per_image=args.crops_per_image,
        augment=True,
        bar_config=bar_config,
    )
    val_dataset = PairedEnhancementDataset(
        val_pairs,
        cache_root=cache_root,
        split="val",
        training=False,
        augment=False,
        bar_config=bar_config,
    )

    pin_memory = device.type == "cuda"
    generator = torch.Generator()
    generator.manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        worker_init_fn=_seed_worker if args.num_workers > 0 else None,
        generator=generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        drop_last=False,
    )

    model_config = PGRConfig(base_width=args.base_width, dropout=args.dropout,
                             residual_limit=args.residual_limit)
    model = PGRNet(model_config).to(device)
    criterion = PGRLoss(
        charb_weight=args.charb_weight,
        ssim_weight=args.ssim_weight,
        grad_weight=args.grad_weight,
        color_weight=args.color_weight,
        lpips_weight=args.lpips_weight,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = len(train_loader)
    total_steps = max(1, args.epochs * steps_per_epoch)
    warmup_steps = min(total_steps, max(0, int(round(args.warmup_epochs * steps_per_epoch))))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        if total_steps <= warmup_steps:
            return 1.0
        progress = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    use_amp = bool(args.amp and device.type == "cuda")
    scaler = _make_grad_scaler(use_amp)
    if args.amp and device.type != "cuda":
        print("warning: amp=True is only used on CUDA; running without AMP", file=sys.stderr)

    print(
        f"device={device} | params={count_parameters(model):,} | "
        f"train_batches={steps_per_epoch} | batch={args.batch_size} | amp={use_amp}"
    )

    config_record = {
        "model_config": asdict(model_config),
        "bar_config": asdict(bar_config),
        "loss": {
            "charb_weight": args.charb_weight,
            "ssim_weight": args.ssim_weight,
            "grad_weight": args.grad_weight,
            "color_weight": args.color_weight,
            "lpips_weight": args.lpips_weight,
        },
        "args": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "train_pairs": len(train_pairs),
        "val_pairs": len(val_pairs),
        "split": split_message,
        "train_files": [str(pair[2]) for pair in train_pairs],
        "val_files": [str(pair[2]) for pair in val_pairs],
    }
    bar_loss, bar_psnr, bar_ssim = evaluate(None, val_loader, criterion, device)
    print(f"BAR baseline | loss={bar_loss:.5f} | PSNR={bar_psnr:.2f} | SSIM={bar_ssim:.4f}")
    config_record["bar_baseline"] = dict(loss=bar_loss, psnr=bar_psnr, ssim=bar_ssim)
    (out_dir / "config.json").write_text(
        json.dumps(config_record, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    csv_path = out_dir / "metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(
            [
                "epoch",
                "lr",
                "train_loss",
                "val_loss",
                "psnr",
                "ssim",
                "train_seconds",
                "epoch_seconds",
                "best",
                "bar_loss",
                "bar_psnr",
                "bar_ssim",
                "delta_psnr",
                "delta_ssim",
            ]
        )

        best_loss = float("inf")
        best_epoch = 0
        best_psnr = 0.0
        best_ssim = 0.0
        epochs_without_improvement = 0

        for epoch in range(1, args.epochs + 1):
            epoch_started = time.perf_counter()
            train_started = time.perf_counter()
            train_loss, _train_components = train_one_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                args.lr,
                lr_lambda,
                steps_per_epoch,
                scaler,
                device,
                use_amp,
                args.grad_clip,
                epoch,
            )
            train_seconds = time.perf_counter() - train_started

            val_loss, val_psnr, val_ssim = evaluate(model, val_loader, criterion, device)
            if not math.isfinite(val_loss):
                raise FloatingPointError(f"non-finite validation loss at epoch {epoch}")
            epoch_seconds = time.perf_counter() - epoch_started
            current_lr = float(optimizer.param_groups[0]["lr"])

            improved = val_loss < best_loss - 1e-8
            if improved:
                best_loss = val_loss
                best_epoch = epoch
                best_psnr = val_psnr
                best_ssim = val_ssim
                epochs_without_improvement = 0
                save_checkpoint(
                    out_dir / "best.pt",
                    model,
                    model_config,
                    bar_config,
                    epoch,
                    val_loss,
                    val_psnr,
                    val_ssim,
                )
            else:
                epochs_without_improvement += 1

            save_checkpoint(
                out_dir / "last.pt",
                model,
                model_config,
                bar_config,
                epoch,
                val_loss,
                val_psnr,
                val_ssim,
            )

            writer.writerow(
                [
                    epoch,
                    f"{current_lr:.8g}",
                    f"{train_loss:.8f}",
                    f"{val_loss:.8f}",
                    f"{val_psnr:.6f}",
                    f"{val_ssim:.6f}",
                    f"{train_seconds:.3f}",
                    f"{epoch_seconds:.3f}",
                    int(improved),
                    f"{bar_loss:.8f}",
                    f"{bar_psnr:.6f}",
                    f"{bar_ssim:.6f}",
                    f"{val_psnr - bar_psnr:.6f}",
                    f"{val_ssim - bar_ssim:.6f}",
                ]
            )
            csv_file.flush()

            print(
                f"Epoch {epoch:03d}/{args.epochs:03d} | train={train_loss:.5f} | "
                f"val={val_loss:.5f} | PSNR={val_psnr:.2f} | SSIM={val_ssim:.4f} | "
                f"lr={current_lr:.2e} | {epoch_seconds:.1f}s"
                + (" | best" if improved else ""),
                flush=True,
            )

            if args.patience > 0 and epochs_without_improvement >= args.patience:
                print(
                    f"early stopping: no validation improvement for {args.patience} epoch(s)",
                    flush=True,
                )
                break

    if best_epoch == 0:
        print("error: training produced no valid checkpoint", file=sys.stderr)
        return 1

    print(
        f"done. best epoch={best_epoch}, val_loss={best_loss:.6f}, "
        f"PSNR={best_psnr:.2f}, SSIM={best_ssim:.4f}"
    )
    print(f"checkpoints: {out_dir / 'best.pt'} and {out_dir / 'last.pt'}")
    if best_loss >= bar_loss:
        print("注意：最佳 PGR-Net 验证损失未优于 BAR，建议先用 bar 模式对比。")
    return 0
