"""PGR-Net 训练与验证，参数在 train.py 中设置。"""

from __future__ import annotations

import csv
import json
import math
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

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
from pgr_net.losses import PGRLoss, ssim  # noqa: E402
from pgr_net.model import PGRConfig, PGRNet, count_parameters  # noqa: E402
from pgr_net.pipeline import reconstruct_tiled, resolve_device  # noqa: E402


@dataclass
class TrainConfig:
    # 数据和 BAR 缓存
    train_raw: Path | str = _SRC_DIR.parent / "data/origin"
    train_ref: Path | str = _SRC_DIR.parent / "data/reference"
    val_raw: Path | str | None = None
    val_ref: Path | str | None = None
    val_ratio: float = 0.1
    cache_dir: Path | str | None = None
    rebuild_cache: bool = False

    # 不填时使用 BAR 默认值
    bar_kappa: float | None = None
    bar_target_brightness: float | None = None
    bar_strength: float | None = None

    # 模型与采样
    base_width: int = 16
    residual_limit: float = 0.25
    crops_per_image: int = 1
    dropout: float = 0.0
    patch_size: int = 256
    batch_size: int = 4
    num_workers: int = 0

    # 优化
    epochs: int = 100
    lr: float = 2e-4
    weight_decay: float = 1e-4
    warmup_epochs: float = 3.0
    grad_clip: float = 1.0
    patience: int = 30
    amp: bool = False

    # 损失权重
    charb_weight: float = 1.0
    ssim_weight: float = 0.2
    grad_weight: float = 0.1
    color_weight: float = 0.1
    lpips_weight: float = 0.0

    # 运行设置
    out_dir: Path | str = _SRC_DIR.parent / "runs/pgr_net_runs"
    device: str = "auto"
    seed: int = 3407

    # 不提供第一轮增强图时，沿用原来的 BAR 缓存流程。
    train_base: Path | str | None = None
    val_base: Path | str | None = None
    group_by_video: bool = False

    def __post_init__(self):
        for name in ("train_raw", "train_base", "train_ref", "val_raw", "val_base", "val_ref",
                     "cache_dir", "out_dir"):
            value = getattr(self, name)
            if value is not None:
                setattr(self, name, Path(value))

        if (self.val_raw is None) != (self.val_ref is None):
            raise ValueError("val_raw 和 val_ref 需同时设置")
        if self.val_base is not None and self.val_raw is None:
            raise ValueError("单独配置 val_base 时也需要 val_raw 和 val_ref")
        if self.epochs < 1 or self.batch_size < 1 or self.lr <= 0:
            raise ValueError("epochs、batch_size 和 lr 必须为正")
        for name in ("num_workers", "weight_decay", "warmup_epochs", "grad_clip", "patience"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} 不能为负")

    def bar_config(self) -> BARConfig:
        options = {
            "kappa": self.bar_kappa,
            "target_background_luminance": self.bar_target_brightness,
            "blend_strength": self.bar_strength,
        }
        return BARConfig(**{k: v for k, v in options.items() if v is not None})


def _seed_worker(worker_id: int) -> None:
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)


def _make_loaders(cfg: TrainConfig, bar: BARConfig, device: torch.device):
    if cfg.train_ref.resolve() == (_SRC_DIR.parent / "data/enhance").resolve():
        raise ValueError("不能用 BAR 自己的输出做训练目标")
    train = discover_pairs(cfg.train_raw, cfg.train_ref)
    if cfg.val_raw is not None:
        val = discover_pairs(cfg.val_raw, cfg.val_ref)
        split = "指定验证集"
    else:
        train, val = split_pairs(train, cfg.val_ratio, cfg.seed, group_by_video=cfg.group_by_video)
        if cfg.group_by_video:
            split = "按视频划分"
        else:
            groups = {p[2].parts[0] for p in train + val}
            grouped = len(groups) > 1 and all(len(p[2].parts) > 1 for p in train + val)
            split = "按子目录划分" if grouped else "按文件划分，注意相邻帧泄漏"

    if {p[0].resolve() for p in train} & {p[0].resolve() for p in val}:
        raise ValueError("训练集与验证集存在重复原图")
    print(f"训练 {len(train)} 张 | 验证 {len(val)} 张 | {split}")

    cache = (cfg.cache_dir or cfg.out_dir / "bar_cache") / f"bar_{bar_config_fingerprint(bar)}"

    def dataset(pairs, name, training):
        separate_val = not training and cfg.val_raw is not None
        base_dir = cfg.val_base if separate_val else cfg.train_base
        ref_dir = cfg.val_ref if separate_val else cfg.train_ref
        if base_dir is None:
            precompute_bar_cache(pairs, cache, name, bar, rebuild=cfg.rebuild_cache, verbose=False)
        elif base_dir.resolve() == ref_dir.resolve():
            raise ValueError("第一轮增强图与训练目标不能是同一目录")
        return PairedEnhancementDataset(
            pairs, base_dir=base_dir, cache_root=cache if base_dir is None else None,
            split=name, training=training, augment=training,
            patch_size=cfg.patch_size, crops_per_image=cfg.crops_per_image, bar_config=bar,
        )

    # 保留原缓存目录名，避免重复生成已有的 BAR 图。
    train_loader = DataLoader(
        dataset(train, "train_yolo", True), batch_size=cfg.batch_size, shuffle=True,
        num_workers=cfg.num_workers, pin_memory=device.type == "cuda",
        worker_init_fn=_seed_worker, generator=torch.Generator().manual_seed(cfg.seed),
    )
    val_loader = DataLoader(dataset(val, "val", False), batch_size=1)
    info = {
        "train_pairs": len(train), "val_pairs": len(val), "split": split,
        "train_files": [str(p[2]) for p in train],
        "val_files": [str(p[2]) for p in val],
    }
    return train_loader, val_loader, info


def _save_checkpoint(path, model, bar, epoch, val_loss, psnr, ssim_value):
    checkpoint = {
        "format": "pgr_net_v2", "epoch": epoch,
        "val_loss": val_loss, "psnr": psnr, "ssim": ssim_value,
        "model_config": asdict(model.config), "bar_config": asdict(bar),
        "model_state": model.state_dict(),
    }
    temp = path.with_name(path.name + ".tmp")
    torch.save(checkpoint, temp)
    temp.replace(path)


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, cfg, epoch) -> float:
    model.train()
    total_loss = 0.0
    total_steps = cfg.epochs * len(loader)
    warmup = min(total_steps, round(cfg.warmup_epochs * len(loader)))
    use_amp = scaler.is_enabled()

    for step, batch in enumerate(loader):
        raw, base, target = (batch[k].to(device, non_blocking=True) for k in ("raw", "base", "target"))

        # 按步预热，随后余弦退火。
        index = (epoch - 1) * len(loader) + step
        if index < warmup:
            lr = cfg.lr * ((index + 1) / warmup)
        else:
            progress = (index - warmup) / (total_steps - warmup)
            lr = cfg.lr * (0.5 * (1 + math.cos(math.pi * progress)))
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", enabled=use_amp):
            prediction = model.reconstruct(raw, base)
        loss = criterion(prediction, target)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"训练损失异常，epoch={epoch}, step={step + 1}")

        scaler.scale(loss).backward()
        if cfg.grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip, error_if_nonfinite=not use_amp)
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item() * raw.size(0)

    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(
    model: PGRNet | None,
    loader: DataLoader,
    criterion: PGRLoss,
    device: torch.device,
) -> tuple[float, float, float]:
    """按原分辨率评估，model=None 时评估 BAR 基线。"""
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
        # 分块计算指标，按面积加权，避免整张大图占满显存。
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
    cfg = config
    device = resolve_device(cfg.device)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    bar = cfg.bar_config()
    model_config = PGRConfig(
        base_width=cfg.base_width, dropout=cfg.dropout, residual_limit=cfg.residual_limit,
    )
    weights = {k: v for k, v in vars(cfg).items() if k.endswith("_weight")}
    if not all(math.isfinite(v) for v in weights.values()):
        raise ValueError("损失权重含 NaN 或 Inf")
    train_loader, val_loader, info = _make_loaders(cfg, bar, device)
    model = PGRNet(model_config).to(device)
    criterion = PGRLoss(**weights).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    use_amp = cfg.amp and device.type == "cuda"
    if hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    print(f"device={device} | params={count_parameters(model):,} | AMP={use_amp}")
    bar_loss, bar_psnr, bar_ssim = evaluate(None, val_loader, criterion, device)
    print(f"BAR | loss={bar_loss:.5f} | PSNR={bar_psnr:.2f} | SSIM={bar_ssim:.4f}")

    out = cfg.out_dir
    out.mkdir(parents=True, exist_ok=True)
    record = {
        **info, "args": asdict(cfg), "model_config": asdict(model_config),
        "bar_config": asdict(bar), "loss": weights,
        "bar_baseline": dict(loss=bar_loss, psnr=bar_psnr, ssim=bar_ssim),
    }
    (out / "config.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )

    best_loss, best_epoch = math.inf, 0
    best_psnr = best_ssim = 0.0
    with (out / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            "epoch", "lr", "train_loss", "val_loss", "psnr", "ssim", "train_seconds",
            "epoch_seconds", "best", "bar_loss", "bar_psnr", "bar_ssim", "delta_psnr", "delta_ssim",
        ])
        for epoch in range(1, cfg.epochs + 1):
            start = time.perf_counter()
            train_loss = train_one_epoch(
                model, train_loader, criterion, optimizer, scaler, device, cfg, epoch
            )
            train_seconds = time.perf_counter() - start
            val_loss, psnr, score = evaluate(model, val_loader, criterion, device)
            if not math.isfinite(val_loss):
                raise FloatingPointError(f"验证损失异常，epoch={epoch}")

            seconds = time.perf_counter() - start
            lr = optimizer.param_groups[0]["lr"]
            improved = val_loss < best_loss - 1e-8
            if improved:
                best_loss, best_epoch = val_loss, epoch
                best_psnr, best_ssim = psnr, score
                _save_checkpoint(out / "best.pt", model, bar, epoch, val_loss, psnr, score)
            _save_checkpoint(out / "last.pt", model, bar, epoch, val_loss, psnr, score)

            writer.writerow([
                epoch, f"{lr:.8g}", f"{train_loss:.8f}", f"{val_loss:.8f}",
                f"{psnr:.6f}", f"{score:.6f}", f"{train_seconds:.3f}", f"{seconds:.3f}",
                int(improved), f"{bar_loss:.8f}", f"{bar_psnr:.6f}", f"{bar_ssim:.6f}",
                f"{psnr - bar_psnr:.6f}", f"{score - bar_ssim:.6f}",
            ])
            file.flush()
            print(
                f"Epoch {epoch}/{cfg.epochs} | train={train_loss:.5f} | val={val_loss:.5f} | "
                f"PSNR={psnr:.2f} | SSIM={score:.4f} | lr={lr:.2e} | {seconds:.1f}s"
                + (" | best" if improved else ""), flush=True,
            )
            if cfg.patience and epoch - best_epoch >= cfg.patience:
                print(f"连续 {cfg.patience} 轮未改善，提前停止")
                break

    print(f"最佳轮次 {best_epoch} | loss={best_loss:.6f} | PSNR={best_psnr:.2f} | SSIM={best_ssim:.4f}")
    print(f"权重已保存到 {out}")
    if best_loss >= bar_loss:
        print("最佳验证损失未优于 BAR")
    return 0
