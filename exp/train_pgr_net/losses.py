"""Losses and image-quality metrics for PGR-Net training."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _gaussian_window(
    window_size: int, sigma: float, channels: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    coordinates = torch.arange(window_size, dtype=dtype, device=device) - window_size // 2
    kernel_1d = torch.exp(-(coordinates**2) / (2.0 * sigma * sigma))
    kernel_1d = kernel_1d / kernel_1d.sum()
    kernel_2d = torch.outer(kernel_1d, kernel_1d)
    return kernel_2d[None, None, :, :].expand(channels, 1, window_size, window_size).contiguous()


def ssim(
    pred: torch.Tensor,
    target: torch.Tensor,
    window_size: int = 11,
    sigma: float = 1.5,
) -> torch.Tensor:
    """Differentiable SSIM for RGB tensors in [0, 1] with shape (B, 3, H, W)."""

    if pred.shape != target.shape:
        raise ValueError("pred and target must have identical shapes")
    if pred.ndim != 4:
        raise ValueError("ssim expects (B, C, H, W) tensors")

    channels = pred.shape[1]
    min_side = min(pred.shape[-2], pred.shape[-1])
    if min_side < 3:
        return torch.ones((), device=pred.device, dtype=pred.dtype)

    window_size = min(window_size, min_side)
    if window_size % 2 == 0:
        window_size -= 1
    if window_size < 3:
        return torch.ones((), device=pred.device, dtype=pred.dtype)

    padding = window_size // 2
    window = _gaussian_window(window_size, sigma, channels, pred.device, torch.float32)

    pred = pred.float()
    target = target.float()
    pred = F.pad(pred, (padding, padding, padding, padding), mode="replicate")
    target = F.pad(target, (padding, padding, padding, padding), mode="replicate")

    mu_x = F.conv2d(pred, window, groups=channels)
    mu_y = F.conv2d(target, window, groups=channels)
    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x2 = F.conv2d(pred * pred, window, groups=channels) - mu_x2
    sigma_y2 = F.conv2d(target * target, window, groups=channels) - mu_y2
    sigma_xy = F.conv2d(pred * target, window, groups=channels) - mu_xy

    c1 = 0.01**2
    c2 = 0.03**2
    numerator = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
    denominator = (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
    return (numerator / denominator).mean()


def charbonnier_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    difference = pred - target
    return torch.mean(torch.sqrt(difference * difference + eps * eps))


def _luma(images: torch.Tensor) -> torch.Tensor:
    weights = torch.tensor(
        [0.2126, 0.7152, 0.0722], device=images.device, dtype=images.dtype
    )
    return torch.sum(images * weights[None, :, None, None], dim=1, keepdim=True)


def gradient_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """L1 difference of luminance gradients (fish outlines and textures)."""

    pred_luma = _luma(pred)
    target_luma = _luma(target)

    pred_dx = pred_luma[:, :, :, 1:] - pred_luma[:, :, :, :-1]
    target_dx = target_luma[:, :, :, 1:] - target_luma[:, :, :, :-1]
    pred_dy = pred_luma[:, :, 1:, :] - pred_luma[:, :, :-1, :]
    target_dy = target_luma[:, :, 1:, :] - target_luma[:, :, :-1, :]

    loss_x = torch.abs(pred_dx - target_dx).mean() if pred_dx.numel() else pred.new_zeros(())
    loss_y = torch.abs(pred_dy - target_dy).mean() if pred_dy.numel() else pred.new_zeros(())
    return loss_x + loss_y


def multiscale_gradient_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Match luminance edges at native, half and quarter resolution."""
    loss = gradient_loss(pred, target)
    norm = 1.0
    for weight in (0.5, 0.25):
        if min(pred.shape[-2:]) < 4:
            break
        pred = F.avg_pool2d(pred, 2)
        target = F.avg_pool2d(target, 2)
        loss = loss + weight * gradient_loss(pred, target)
        norm += weight
    return loss / norm


def psnr(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean PSNR over a batch, assuming pixel values in [0, 1].

    Returns one value per image so that callers can average over a dataset.
    """

    mse = torch.mean((pred.float() - target.float()) ** 2, dim=(1, 2, 3))
    return 10.0 * torch.log10(1.0 / torch.clamp(mse, min=1e-12))


class PGRLoss(nn.Module):
    """Weighted image-restoration loss.

    ``ssim_weight`` multiplies ``1 - SSIM``. ``lpips_weight`` is optional and
    requires the separate ``lpips`` package; the default of zero means LPIPS is
    never imported.
    """

    def __init__(
        self,
        charb_weight: float = 1.0,
        ssim_weight: float = 0.2,
        grad_weight: float = 0.1,
        lpips_weight: float = 0.0,
        lpips_net: str = "alex",
        color_weight: float = 0.1,
    ) -> None:
        super().__init__()
        for name, value in {
            "charb_weight": charb_weight,
            "ssim_weight": ssim_weight,
            "grad_weight": grad_weight,
            "lpips_weight": lpips_weight,
            "color_weight": color_weight,
        }.items():
            if value < 0.0:
                raise ValueError(f"{name} must be >= 0")

        self.charb_weight = float(charb_weight)
        self.ssim_weight = float(ssim_weight)
        self.grad_weight = float(grad_weight)
        self.color_weight = float(color_weight)
        if not any((charb_weight, ssim_weight, grad_weight, color_weight, lpips_weight)):
            raise ValueError("at least one image loss must be enabled")
        self.lpips_weight = float(lpips_weight)

        self.lpips_model: Optional[nn.Module] = None
        if self.lpips_weight > 0.0:
            try:
                import lpips as lpips_library
            except ImportError as exc:  # pragma: no cover - depends on the environment
                raise ImportError(
                    "lpips_weight > 0 requires the optional 'lpips' package. "
                    "Install it with 'pip install lpips' or keep lpips_weight=0."
                ) from exc
            self.lpips_model = lpips_library.LPIPS(net=lpips_net)
            for parameter in self.lpips_model.parameters():
                parameter.requires_grad_(False)
            self.lpips_model.eval()

    def forward(self, pred: torch.Tensor, target: torch.Tensor, return_components: bool = False):
        pred = pred.float()
        target = target.float()

        total = pred.new_tensor(0.0)
        components: dict[str, float] = {}

        if self.charb_weight > 0.0:
            charb = charbonnier_loss(pred, target)
            total = total + self.charb_weight * charb
            components["charb"] = float(charb.detach())

        if self.ssim_weight > 0.0:
            ssim_value = ssim(pred, target)
            ssim_loss = 1.0 - ssim_value
            total = total + self.ssim_weight * ssim_loss
            components["ssim_loss"] = float(ssim_loss.detach())

        if self.grad_weight > 0.0:
            grad = multiscale_gradient_loss(pred, target)
            total = total + self.grad_weight * grad
            components["grad"] = float(grad.detach())

        if self.color_weight > 0.0:
            # Penalize low-frequency colour casts separately from luminance.
            size = min(16, *pred.shape[-2:])
            diff = F.avg_pool2d(pred - target, size, ceil_mode=True)
            color = (diff - _luma(diff)).abs().mean()
            total = total + self.color_weight * color
            components["color"] = float(color.detach())

        if self.lpips_model is not None:
            self.lpips_model.eval()
            lpips_value = self.lpips_model(pred * 2.0 - 1.0, target * 2.0 - 1.0)
            lpips_value = lpips_value.mean()
            total = total + self.lpips_weight * lpips_value
            components["lpips"] = float(lpips_value.detach())

        components["total"] = float(total.detach())
        if return_components:
            return total, components
        return total
