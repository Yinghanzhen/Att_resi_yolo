"""Paired dataset, BAR cache and training/validation splitting for PGR-Net."""

from __future__ import annotations

import hashlib
import json
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

# This folder lives at <project>/exp/train_pgr_net; make src importable when
# the training scripts are run directly instead of through the project root.
_HERE = Path(__file__).resolve().parent
_SRC_DIR = _HERE.parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from bar import (  # noqa: E402
    BARConfig,
    BAREnhancer,
    IMAGE_EXTENSIONS,
    load_rgb_image,
    save_rgb_image,
)

ImagePair = tuple[Path, Path, Path]


def discover_pairs(raw_dir: str | Path, ref_dir: str | Path) -> list[ImagePair]:
    """Find raw/reference pairs with the same relative stem.

    ``raw_dir`` and ``ref_dir`` may use different image extensions. The
    reference directory must mirror the raw directory structure (the matching
    file name stem is required).
    """

    raw_dir = Path(raw_dir).resolve()
    ref_dir = Path(ref_dir).resolve()
    if not raw_dir.is_dir():
        raise NotADirectoryError(f"raw directory not found: {raw_dir}")
    if not ref_dir.is_dir():
        raise NotADirectoryError(
            f"缺少独立参考图目录 {ref_dir}。请准备与原图同名、同尺寸、对齐的精修图，"
            "不要使用 BAR 自动输出作为训练目标。"
        )
    if raw_dir == ref_dir:
        raise ValueError("raw and reference directories must differ")

    raw_files = sorted(
        path
        for path in raw_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not raw_files:
        raise FileNotFoundError(f"no supported images found in {raw_dir}")

    ref_index: dict[tuple[Path, str], Path] = {}
    for path in sorted(ref_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            key = (path.parent.relative_to(ref_dir), path.stem)
            if key in ref_index:
                raise ValueError(f"ambiguous reference for {key}: {ref_index[key]} and {path}")
            ref_index[key] = path

    pairs: list[ImagePair] = []
    missing: list[Path] = []
    for raw_path in raw_files:
        relative = raw_path.relative_to(raw_dir)
        ref_path = ref_index.get((relative.parent, relative.stem))
        if ref_path is None:
            missing.append(relative)
        else:
            pairs.append((raw_path, ref_path, relative))

    if missing:
        examples = ", ".join(str(path) for path in missing[:5])
        raise FileNotFoundError(
            f"{len(missing)} raw image(s) have no matching reference image. "
            f"Examples: {examples}"
        )
    return pairs


def split_pairs(
    pairs: Sequence[ImagePair], val_ratio: float = 0.1, seed: int = 3407
) -> tuple[list[ImagePair], list[ImagePair]]:
    """Split pairs into train/val.

    If images are stored in sub-directories, the top-level directory is treated
    as a group (for example, one fish pond) and groups are held out together.
    For flat directories this becomes a file-level random split. A file-level
    split is also used as a fallback when the directory groups cannot produce
    both a train and a validation subset.
    """

    pairs = list(pairs)
    if len(pairs) < 2:
        raise ValueError("at least two image pairs are required for a train/val split")
    if not (0.0 < val_ratio < 1.0):
        raise ValueError("val_ratio must be in (0, 1)")

    groups: dict[tuple[str, str], list[ImagePair]] = {}
    for pair in pairs:
        relative = pair[2]
        if len(relative.parts) > 1:
            key = ("dir", relative.parts[0])
        else:
            key = ("file", relative.name)
        groups.setdefault(key, []).append(pair)

    rng = random.Random(seed)
    group_keys = sorted(groups)
    rng.shuffle(group_keys)

    target_val = max(1, min(len(pairs) - 1, int(round(len(pairs) * val_ratio))))
    train: list[ImagePair] = []
    val: list[ImagePair] = []

    if len(groups) >= 2:
        for key in group_keys:
            group = groups[key]
            if len(val) < target_val and len(pairs) - len(val) - len(group) >= 1:
                val.extend(group)
            else:
                train.extend(group)

    if not train or not val:
        shuffled = list(pairs)
        rng.shuffle(shuffled)
        val = shuffled[:target_val]
        train = shuffled[target_val:]

    train = sorted(train, key=lambda pair: str(pair[2]))
    val = sorted(val, key=lambda pair: str(pair[2]))
    return train, val


def bar_config_fingerprint(config: BARConfig) -> str:
    payload = json.dumps(asdict(config), sort_keys=True, ensure_ascii=True)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:10]


def bar_cache_file(cache_root: str | Path, split: str, relative: Path) -> Path:
    """Cache path for the BAR base of one raw image."""

    return Path(cache_root) / split / relative.parent / f"{relative.name}.png"


def precompute_bar_cache(
    pairs: Sequence[ImagePair],
    cache_root: str | Path,
    split: str,
    bar_config: Optional[BARConfig] = None,
    *,
    rebuild: bool = False,
    verbose: bool = True,
) -> None:
    """Compute and store BAR base images once for a dataset split."""

    bar_config = bar_config or BARConfig()
    enhancer = BAREnhancer(bar_config)
    total = len(pairs)
    computed = 0
    reused = 0
    started = time.perf_counter()
    report_every = max(1, total // 10)

    for index, (raw_path, _ref_path, relative) in enumerate(pairs, start=1):
        target = bar_cache_file(cache_root, split, relative)
        if target.is_file() and not rebuild and target.stat().st_mtime_ns >= raw_path.stat().st_mtime_ns:
            reused += 1
            continue

        raw = load_rgb_image(raw_path)
        base = enhancer.enhance(raw)
        target.parent.mkdir(parents=True, exist_ok=True)
        temp = target.with_name(f"{target.stem}.tmp{target.suffix}")
        save_rgb_image(base, temp)
        temp.replace(target)
        computed += 1

        if verbose and (computed % report_every == 0 or index == total):
            print(
                f"[BAR cache:{split}] {index}/{total} "
                f"(computed={computed}, reused={reused})",
                flush=True,
            )

    if verbose:
        elapsed = time.perf_counter() - started
        print(
            f"[BAR cache:{split}] done: computed={computed}, reused={reused}, "
            f"time={elapsed:.1f}s, dir={Path(cache_root) / split}",
            flush=True,
        )


def _pad_to_minimum(array: np.ndarray, minimum: int) -> np.ndarray:
    height, width = array.shape[:2]
    pad_h = max(0, minimum - height)
    pad_w = max(0, minimum - width)
    if pad_h == 0 and pad_w == 0:
        return array
    can_reflect = height > 1 and width > 1 and pad_h < height and pad_w < width
    mode = "reflect" if can_reflect else "edge"
    return np.pad(array, ((0, pad_h), (0, pad_w), (0, 0)), mode=mode)


def _training_crop(
    raw: np.ndarray, base: np.ndarray, target: np.ndarray, patch_size: int, augment: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    raw = _pad_to_minimum(raw, patch_size)
    base = _pad_to_minimum(base, patch_size)
    target = _pad_to_minimum(target, patch_size)

    height, width = raw.shape[:2]
    top = random.randint(0, height - patch_size)
    left = random.randint(0, width - patch_size)
    raw = raw[top : top + patch_size, left : left + patch_size]
    base = base[top : top + patch_size, left : left + patch_size]
    target = target[top : top + patch_size, left : left + patch_size]

    if augment:
        if random.random() < 0.5:
            raw, base, target = [array[:, ::-1] for array in (raw, base, target)]
        if random.random() < 0.5:
            raw, base, target = [array[::-1, :] for array in (raw, base, target)]
        rotations = random.randrange(4)
        if rotations:
            raw = np.rot90(raw, rotations, axes=(0, 1))
            base = np.rot90(base, rotations, axes=(0, 1))
            target = np.rot90(target, rotations, axes=(0, 1))
    return raw, base, target


def _to_tensor(rgb: np.ndarray) -> torch.Tensor:
    array = np.ascontiguousarray(rgb).astype(np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1)


class PairedEnhancementDataset(Dataset):
    """Dataset returning ``raw``, ``BAR base`` and ``manual reference``.

    Training mode performs a random crop and geometric augmentation. Validation
    mode keeps full images; use batch size one for validation because different
    image resolutions cannot be stacked.
    """

    def __init__(
        self,
        pairs: Sequence[ImagePair],
        cache_root: Optional[str | Path] = None,
        split: str = "train",
        training: bool = True,
        patch_size: int = 256,
        augment: bool = True,
        bar_config: Optional[BARConfig] = None,
        crops_per_image: int = 1,
    ) -> None:
        if not pairs:
            raise ValueError("pairs must not be empty")
        if patch_size < 8:
            raise ValueError("patch_size must be >= 8")

        self.pairs = list(pairs)
        self.cache_root = Path(cache_root) if cache_root is not None else None
        self.split = split
        self.training = bool(training)
        self.crops_per_image = crops_per_image if training else 1
        if self.crops_per_image < 1:
            raise ValueError("crops_per_image must be positive")
        self.patch_size = int(patch_size)
        self.augment = bool(augment)
        self.bar_config = bar_config or BARConfig()
        self.bar_enhancer = BAREnhancer(self.bar_config)

    def __len__(self) -> int:
        return len(self.pairs) * self.crops_per_image

    def __getitem__(self, index: int) -> dict:
        if index >= len(self):
            raise IndexError(index)
        raw_path, ref_path, relative = self.pairs[index % len(self.pairs)]
        raw = load_rgb_image(raw_path)
        target = load_rgb_image(ref_path)

        if raw.shape != target.shape:
            raise ValueError(
                f"size mismatch for {relative}: raw {raw.shape[:2]} vs reference "
                f"{target.shape[:2]}"
            )

        base = None
        if self.cache_root is not None:
            cache_path = bar_cache_file(self.cache_root, self.split, relative)
            if cache_path.is_file():
                base = load_rgb_image(cache_path)
        if base is None:
            base = self.bar_enhancer.enhance(raw)
        if base.shape != raw.shape:
            raise ValueError(
                f"BAR cache size mismatch for {relative}: {base.shape[:2]} vs {raw.shape[:2]}"
            )

        if self.training:
            raw, base, target = _training_crop(
                raw, base, target, self.patch_size, self.augment
            )

        return {
            "raw": _to_tensor(raw),
            "base": _to_tensor(base),
            "target": _to_tensor(target),
            "name": str(relative),
        }
