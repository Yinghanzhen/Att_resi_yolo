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


def _image_index(directory: Path) -> dict[Path, Path]:
    index = {}
    for path in directory.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            key = path.relative_to(directory).with_suffix("")
            if key in index:
                raise ValueError(f"同名图片重复: {index[key]} 和 {path}")
            index[key] = path
    return index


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
        raise NotADirectoryError(f"缺少目标图片目录: {ref_dir}")
    if raw_dir == ref_dir:
        raise ValueError("raw and reference directories must differ")

    raw_files = sorted(
        path
        for path in raw_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not raw_files:
        raise FileNotFoundError(f"no supported images found in {raw_dir}")

    ref_index = _image_index(ref_dir)

    pairs: list[ImagePair] = []
    missing: list[Path] = []
    for raw_path in raw_files:
        relative = raw_path.relative_to(raw_dir)
        ref_path = ref_index.get(relative.with_suffix(""))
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
    pairs: Sequence[ImagePair], val_ratio: float = 0.1, seed: int = 3407, *, group_by_video: bool = False
) -> tuple[list[ImagePair], list[ImagePair]]:
    """按视频划分时保留整段视频，否则优先按子目录划分，无法分组时按文件划分。"""

    pairs = list(pairs)
    if len(pairs) < 2:
        raise ValueError("at least two image pairs are required for a train_yolo/val split")
    if not (0.0 < val_ratio < 1.0):
        raise ValueError("val_ratio must be in (0, 1)")

    groups: dict[tuple[str, str], list[ImagePair]] = {}
    for pair in pairs:
        relative = pair[2]
        if group_by_video:
            video, _, frame = relative.stem.rpartition("_f")
            if not video or not frame.isdigit():
                raise ValueError(f"按视频划分需要文件名以 _f帧号 结尾: {relative}")
            key = ("video", str(relative.parent / video))
        elif len(relative.parts) > 1:
            key = ("dir", relative.parts[0])
        else:
            key = ("file", relative.name)
        groups.setdefault(key, []).append(pair)

    if group_by_video and len(groups) < 2:
        raise ValueError("按视频划分至少需要两个视频")
    rng = random.Random(seed)
    group_keys = sorted(groups)
    rng.shuffle(group_keys)

    target_val = max(1, min(len(pairs) - 1, int(round(len(pairs) * val_ratio))))
    train: list[ImagePair] = []
    val: list[ImagePair] = []

    if group_by_video:
        # 优先用完整的小视频凑近目标数量，相同大小时保留随机顺序。
        group_keys.sort(key=lambda k: abs(len(groups[k]) - target_val))

    if len(groups) >= 2:
        for key in group_keys:
            group = groups[key]
            remaining = target_val - len(val)
            closer = abs(remaining - len(group)) < abs(remaining)
            if group_by_video and val and not closer:
                train.extend(group)
            elif remaining > 0 and len(pairs) - len(val) - len(group) >= 1:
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
    """Dataset returning ``raw``, ``BAR base`` and ``target``.

    Training mode performs a random crop and geometric augmentation. Validation
    mode keeps full images; use batch size one for validation because different
    image resolutions cannot be stacked.
    """

    def __init__(
        self,
        pairs: Sequence[ImagePair],
        cache_root: Optional[str | Path] = None,
        split: str = "train_yolo",
        training: bool = True,
        patch_size: int = 256,
        augment: bool = True,
        bar_config: Optional[BARConfig] = None,
        crops_per_image: int = 1,
        base_dir: Optional[str | Path] = None,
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
        self.base_files = None
        if base_dir is not None:
            index = _image_index(Path(base_dir))
            self.base_files = {}
            for raw, target, relative in pairs:
                path = index.get(relative.with_suffix(""))
                if path is None:
                    raise FileNotFoundError(f"缺少第一轮增强图: {base_dir} / {relative}")
                if path.resolve() in (raw.resolve(), target.resolve()):
                    raise ValueError(f"第一轮增强图需独立于原图和目标图: {relative}")
                self.base_files[relative] = path
        else:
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
        if self.base_files is not None:
            base = load_rgb_image(self.base_files[relative])
        elif self.cache_root is not None:
            cache_path = bar_cache_file(self.cache_root, self.split, relative)
            if cache_path.is_file():
                base = load_rgb_image(cache_path)
        if base is None:
            base = self.bar_enhancer.enhance(raw)
        if base.shape != raw.shape:
            raise ValueError(
                f"Base image size mismatch for {relative}: {base.shape[:2]} vs {raw.shape[:2]}"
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
