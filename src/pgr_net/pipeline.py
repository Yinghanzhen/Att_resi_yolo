"""Inference pipeline: BAR first, then PGR-Net residual prediction."""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path
from typing import Optional

import numpy as np
import torch

try:  # when ``src`` is on sys.path / the script is run directly
    from bar import BARConfig, BAREnhancer, load_rgb_image, save_rgb_image
except ImportError:  # when imported as ``src.pgr_net_runs`` from the project root
    from ..bar import BARConfig, BAREnhancer, load_rgb_image, save_rgb_image

from .model import PGRConfig, PGRNet, load_model_config


def resolve_device(device: str | torch.device | None = "auto") -> torch.device:
    """Resolve ``auto`` / CUDA / CPU device names."""

    if isinstance(device, torch.device):
        return device
    if device is None or str(device).lower() == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    resolved = torch.device(str(device))
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
    return resolved


def _torch_load(checkpoint_path: Path) -> dict:
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except TypeError:
        # Older PyTorch versions do not support the weights_only argument.
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if not isinstance(checkpoint, dict):
        raise ValueError(f"checkpoint is not a dictionary: {checkpoint_path}")
    return checkpoint


def _bar_config_from_dict(values: dict) -> BARConfig:
    if not isinstance(values, dict):
        raise ValueError("bar_config in checkpoint is not a dictionary")
    allowed = {field.name for field in fields(BARConfig)}
    unknown = set(values) - allowed
    if unknown:
        raise ValueError(f"unknown BARConfig keys in checkpoint: {sorted(unknown)}")
    return BARConfig(**values)


def _rgb_uint8_to_tensor(rgb: np.ndarray) -> torch.Tensor:
    # Copy to guarantee a C-contiguous, writable array for torch.from_numpy.
    array = np.array(rgb, dtype=np.uint8, order="C", copy=True)
    tensor = torch.from_numpy(array).to(dtype=torch.float32) / 255.0
    return tensor.permute(2, 0, 1).unsqueeze(0)


def _tensor_to_rgb_uint8(tensor: torch.Tensor) -> np.ndarray:
    array = tensor[0].detach().cpu().permute(1, 2, 0).numpy()
    return np.clip(np.rint(array * 255.0), 0, 255).astype(np.uint8)


def _tile_starts(length: int, size: int, overlap: int) -> list[int]:
    if length <= size:
        return [0]
    starts = list(range(0, length - size + 1, size - overlap))
    if starts[-1] != length - size:
        starts.append(length - size)
    return starts


@torch.no_grad()
def reconstruct_tiled(model: PGRNet, raw: torch.Tensor, base: torch.Tensor,
                      tile_size: int = 512, overlap: int = 64) -> torch.Tensor:
    """Blend overlapping residuals on CPU. Only the current tile needs accelerator memory."""
    if tile_size < 0 or overlap < 0 or (tile_size and overlap >= tile_size):
        raise ValueError("require 0 <= overlap < tile_size, or tile_size=0 for full frame")
    device = next(model.parameters()).device
    h, w = raw.shape[-2:]
    if not tile_size or max(h, w) <= tile_size:
        out = model.reconstruct(raw.to(device), base.to(device)).cpu()
    else:
        accum = torch.zeros_like(base, device="cpu")
        weights = torch.zeros((h, w))
        # Positive endpoints also cover image borders and one-pixel dimensions.
        def window(n):
            return torch.hann_window(n + 2, periodic=False)[1:-1].clamp_min(1e-3)

        blend = torch.outer(window(min(h, tile_size)), window(min(w, tile_size)))
        for y in _tile_starts(h, tile_size, overlap):
            for x in _tile_starts(w, tile_size, overlap):
                roi = (..., slice(y, y + tile_size), slice(x, x + tile_size))
                delta = model(raw[roi].to(device), base[roi].to(device))
                accum[roi] += delta.cpu() * blend
                weights[roi] += blend
        out = accum.div_(weights).add_(base.cpu()).clamp_(0, 1)
    if not torch.isfinite(out).all():
        raise FloatingPointError("non-finite PGR-Net output")
    return out


class PGRPipeline:
    """BAR base enhancement followed by a trained residual U-Net.

    The network always receives two inputs: the raw RGB image and its BAR base.
    Its final output is ``base + residual`` clipped to [0, 1]. The BAR stage is
    the same training-free implementation used during training, and its
    configuration is loaded from the checkpoint so inference matches training.
    """

    def __init__(
        self,
        model: PGRNet,
        bar_config: Optional[BARConfig] = None,
        device: str | torch.device | None = "auto",
        tile_size: int = 512,
        overlap: int = 64,
    ) -> None:
        self.tile_size = tile_size
        self.overlap = overlap
        self.device = resolve_device(device)
        self.model = model.to(self.device).eval()
        self.bar_config = bar_config or BARConfig()
        self.bar = BAREnhancer(self.bar_config)

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        device: str | torch.device | None = "auto",
        tile_size: int = 512,
        overlap: int = 64,
    ) -> "PGRPipeline":
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"checkpoint not found: {checkpoint_path}")

        checkpoint = _torch_load(checkpoint_path)
        if "model_state" not in checkpoint:
            raise ValueError(
                "checkpoint has no 'model_state'; expected a checkpoint written by "
                "exp/train_pgr_net/train_yolo.py"
            )

        model_config = load_model_config(checkpoint.get("model_config", {}))
        model = PGRNet(model_config)
        state = checkpoint["model_state"]
        model.load_state_dict(state, strict=True)
        bar_config = _bar_config_from_dict(checkpoint.get("bar_config", {}))

        pipeline = cls(model=model, bar_config=bar_config, device=device,
                       tile_size=tile_size, overlap=overlap)
        pipeline.checkpoint_epoch = checkpoint.get("epoch")
        pipeline.checkpoint_metrics = {
            key: checkpoint.get(key) for key in ("val_loss", "psnr", "ssim")
        }
        return pipeline

    def enhance(self, rgb: np.ndarray, return_base: bool = False):
        """Enhance one RGB uint8 image.

        Parameters
        ----------
        rgb:
            HWC RGB uint8 image.
        return_base:
            When True, also return the intermediate BAR base image.
        """

        rgb = np.asarray(rgb)
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("rgb must have shape (H, W, 3)")
        if rgb.dtype != np.uint8:
            raise TypeError("enhance() expects RGB uint8 input")

        base = self.bar.enhance(rgb)
        raw_tensor = _rgb_uint8_to_tensor(rgb)
        base_tensor = _rgb_uint8_to_tensor(base)

        with torch.inference_mode():
            final_tensor = reconstruct_tiled(
                self.model, raw_tensor, base_tensor, self.tile_size, self.overlap
            )
            final = _tensor_to_rgb_uint8(final_tensor)

        if return_base:
            return final, base
        return final

    def enhance_file(self, input_path, output_path, **save_kwargs):
        """Enhance one image file and return the output path."""

        rgb = load_rgb_image(input_path)
        enhanced = self.enhance(rgb)
        save_rgb_image(enhanced, output_path, **save_kwargs)
        return output_path
