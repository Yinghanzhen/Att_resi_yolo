"""Training-free BAR (Background-Anchored Retinex) image enhancement.

The implementation follows three ideas:

1. Estimate a smooth water-background luminance field from the bright water
   pixels, ignoring darker fish, and use it as a per-image illumination/flat-
   field reference.
2. Normalize the image by that field and apply a partial white balance based on
   the estimated water chromaticity.
3. Restore display brightness, perform noise-aware edge-preserving denoising,
   and enhance mid-scale detail while suppressing residual noise using
   multi-scale local-mean decomposition and soft thresholding.

Only NumPy and Pillow are required, so the module can run on machines without
OpenCV or a GPU.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from PIL import Image, ImageFilter

_LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


@dataclass
class BARConfig:
    """Parameters of the BAR enhancement algorithm.

    All parameters are global, hand-tunable constants. The algorithm itself
    still adapts to every image through the estimates of background luminance,
    water colour, noise level and brightness percentiles.
    """

    # ---- background luminance field -------------------------------------
    bg_max_side: int = 256
    """Maximum side length (pixels) used to estimate the smooth background."""

    bg_window: int = 21
    """Rank-filter window on the low-resolution image.

    It should be wider than the short axis of a fish, not necessarily longer
    than the whole fish. Larger windows are more robust but blur the estimated
    background illumination.
    """

    bg_percentile: float = 0.85
    """High percentile used as the local water-background brightness."""

    bg_blur_radius: float = 2.0
    """Gaussian smoothing radius applied to the low-resolution background."""

    # ---- background colour / partial white balance ----------------------
    bg_ratio_min: float = 0.75
    bg_ratio_max: float = 1.60
    """Allowed range of pixel luminance / local background luminance for
    background-colour estimation."""

    bg_gradient_percentile: float = 0.60
    """Only pixels with a gradient below this percentile are used for estimating
    the water colour, reducing the influence of fish edges and highlights."""

    kappa: float = 0.50
    """White-balance strength. 0 keeps the cast, 1 neutralizes the background.
    Values below 1 preserve the natural yellowish pond colour and fish colour."""

    max_color_gain: float = 4.0
    """Clip for per-channel white-balance gains to avoid numerical blow-ups."""

    # ---- exposure --------------------------------------------------------
    target_background_luminance: float = 0.35
    """Target linear luminance of the water background (0..1).

    With ``avoid_darkening=True`` this is a lower bound: if the original image
    background is already brighter, its brightness is preserved.
    """

    avoid_darkening: bool = True

    # ---- detail enhancement ---------------------------------------------
    denoise_radius: int = 2
    denoise_sigma_scale: float = 1.5
    """Edge-preserving luminance denoising before detail enhancement.

    The guided-filter regularizer is ``(denoise_sigma_scale * sigma) ** 2``.
    Set ``denoise_sigma_scale=0`` to disable this denoising step.
    """

    fine_radius: int = 2
    middle_radius: int = 12
    reference_size: int = 640
    """Radii are defined at ``reference_size``. They are scaled by
    ``min(H, W) / reference_size`` at runtime so that the detail scales follow
    the image resolution."""

    detail_gain_fine: float = 0.35
    detail_gain_middle: float = 0.45
    noise_gate: float = 1.5
    """Fine details below ``noise_gate * sigma`` are softly shrunk."""

    # ---- output blending --------------------------------------------------
    blend_strength: float = 1.0
    """Final blend with the input in sRGB space: 1.0 = full BAR output."""

    def __post_init__(self) -> None:
        if self.bg_max_side < 8:
            raise ValueError("bg_max_side must be >= 8")
        if self.bg_window < 3:
            raise ValueError("bg_window must be >= 3")
        if not (0.0 < self.bg_percentile < 1.0):
            raise ValueError("bg_percentile must be in (0, 1)")
        if self.bg_blur_radius < 0.0:
            raise ValueError("bg_blur_radius must be >= 0")
        if not (0.0 < self.bg_ratio_min < self.bg_ratio_max):
            raise ValueError("background luminance ratio range is invalid")
        if not (0.0 < self.bg_gradient_percentile < 1.0):
            raise ValueError("bg_gradient_percentile must be in (0, 1)")
        if not (0.0 <= self.kappa <= 1.0):
            raise ValueError("kappa must be in [0, 1]")
        if self.max_color_gain < 1.0:
            raise ValueError("max_color_gain must be >= 1")
        if not (0.0 < self.target_background_luminance < 1.0):
            raise ValueError("target_background_luminance must be in (0, 1)")
        if self.denoise_radius < 1:
            raise ValueError("denoise_radius must be >= 1")
        if self.denoise_sigma_scale < 0.0:
            raise ValueError("denoise_sigma_scale must be >= 0")
        if self.fine_radius < 1 or self.middle_radius <= self.fine_radius:
            raise ValueError("require 1 <= fine_radius < middle_radius")
        if self.reference_size < 1:
            raise ValueError("reference_size must be >= 1")
        if self.detail_gain_fine < 0.0 or self.detail_gain_middle < 0.0:
            raise ValueError("detail gains must be >= 0")
        if self.noise_gate < 0.0:
            raise ValueError("noise_gate must be >= 0")
        if not (0.0 <= self.blend_strength <= 1.0):
            raise ValueError("blend_strength must be in [0, 1]")


# ---------------------------------------------------------------------------
# colour and basic filters
# ---------------------------------------------------------------------------


def _srgb_to_linear(c: np.ndarray) -> np.ndarray:
    """sRGB-encoded values in [0, 1] to linear RGB."""

    c = np.clip(c, 0.0, 1.0).astype(np.float32, copy=False)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(
        np.float32
    )


def _linear_to_srgb(x: np.ndarray) -> np.ndarray:
    """Linear RGB values to sRGB encoding. Inputs outside [0, 1] are clipped."""

    x = np.clip(x, 0.0, 1.0).astype(np.float32, copy=False)
    return np.where(
        x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1.0 / 2.4) - 0.055
    ).astype(np.float32)


def _luminance(rgb: np.ndarray) -> np.ndarray:
    """Rec.709 luminance of an (H, W, 3) array."""

    return np.tensordot(rgb, _LUMA, axes=([-1], [0])).astype(np.float32)


def _box_filter(img: np.ndarray, radius: int) -> np.ndarray:
    """Mean filter using an integral image (reflect padding at the borders)."""

    radius = int(radius)
    if radius <= 0:
        return img.astype(np.float32, copy=False)

    h, w = img.shape
    if h == 0 or w == 0:
        return img.astype(np.float32, copy=True)

    pad_mode = "reflect" if min(h, w) > radius else "edge"
    padded = np.pad(
        img.astype(np.float64, copy=False),
        ((radius, radius), (radius, radius)),
        mode=pad_mode,
    )

    integral = np.zeros((padded.shape[0] + 1, padded.shape[1] + 1), dtype=np.float64)
    integral[1:, 1:] = np.cumsum(np.cumsum(padded, axis=0), axis=1)

    k = 2 * radius + 1
    total = (
        integral[k : k + h, k : k + w]
        - integral[0:h, k : k + w]
        - integral[k : k + h, 0:w]
        + integral[0:h, 0:w]
    )
    return (total / float(k * k)).astype(np.float32)


def _guided_filter(
    guide: np.ndarray, src: np.ndarray, radius: int, eps: float
) -> np.ndarray:
    """Grey-guide guided filter (He et al.) using box filters."""

    guide = guide.astype(np.float32, copy=False)
    src = src.astype(np.float32, copy=False)

    mean_i = _box_filter(guide, radius)
    mean_p = _box_filter(src, radius)
    corr_i = _box_filter(guide * guide, radius)
    corr_ip = _box_filter(guide * src, radius)

    var_i = np.maximum(corr_i - mean_i * mean_i, 0.0)
    cov_ip = corr_ip - mean_i * mean_p
    a = cov_ip / (var_i + float(eps))
    b = mean_p - a * mean_i

    mean_a = _box_filter(a, radius)
    mean_b = _box_filter(b, radius)
    return (mean_a * guide + mean_b).astype(np.float32)


def _gradient_magnitude(img: np.ndarray) -> np.ndarray:
    """Simple central-difference gradient magnitude of a 2-D array."""

    gx = np.zeros_like(img, dtype=np.float32)
    gy = np.zeros_like(img, dtype=np.float32)
    if img.shape[1] > 1:
        gx[:, 1:-1] = 0.5 * (img[:, 2:] - img[:, :-2])
        gx[:, 0] = img[:, 1] - img[:, 0]
        gx[:, -1] = img[:, -1] - img[:, -2]
    if img.shape[0] > 1:
        gy[1:-1, :] = 0.5 * (img[2:, :] - img[:-2, :])
        gy[0, :] = img[1, :] - img[0, :]
        gy[-1, :] = img[-1, :] - img[-2, :]
    return np.sqrt(gx * gx + gy * gy).astype(np.float32)


# ---------------------------------------------------------------------------
# per-image statistics
# ---------------------------------------------------------------------------


def _odd_window(window: int, limit: int) -> int:
    window = int(min(window, max(3, limit)))
    if window % 2 == 0:
        window -= 1
    return max(1, window)


def _estimate_background_luminance(y_lin: np.ndarray, cfg: BARConfig) -> np.ndarray:
    """Estimate the smooth water-background luminance field.

    Fish are darker than the surrounding water. A local high-percentile filter
    therefore selects the water side of each neighbourhood while rejecting fish
    bodies. The estimate is computed at low resolution; encoding/decoding via
    sRGB keeps more resolution in dark (low-light) parts of the image than
    working directly on eight-bit linear luminance.
    """

    h, w = y_lin.shape
    if min(h, w) < 3:
        return np.clip(y_lin, 1e-4, None).astype(np.float32)

    y_srgb = _linear_to_srgb(y_lin)
    y_img = Image.fromarray(y_srgb.astype(np.float32))

    scale = max(h, w) / float(max(1, cfg.bg_max_side))
    if scale > 1.0:
        low_w = max(1, int(round(w / scale)))
        low_h = max(1, int(round(h / scale)))
        y_low = np.asarray(
            y_img.resize((low_w, low_h), Image.Resampling.BOX), dtype=np.float32
        )
    else:
        low_w, low_h = w, h
        y_low = y_srgb.astype(np.float32)

    quantized = np.clip(np.rint(y_low * 255.0), 0, 255).astype(np.uint8)
    bg_img = Image.fromarray(quantized)
    window = _odd_window(cfg.bg_window, min(low_h, low_w) - 1 if min(low_h, low_w) > 3 else 3)

    if window >= 3:
        rank = int(round(cfg.bg_percentile * (window * window - 1)))
        rank = max(0, min(window * window - 1, rank))
        bg_img = bg_img.filter(ImageFilter.RankFilter(window, rank))

    if cfg.bg_blur_radius > 0:
        bg_img = bg_img.filter(ImageFilter.GaussianBlur(radius=float(cfg.bg_blur_radius)))

    bg_srgb = (
        np.asarray(bg_img.resize((w, h), Image.Resampling.BICUBIC), dtype=np.float32)
        / 255.0
    )
    bg_lin = _srgb_to_linear(bg_srgb)
    return np.clip(bg_lin, 1e-4, 1.0).astype(np.float32)


def _estimate_water_color(
    rgb_lin: np.ndarray,
    y_lin: np.ndarray,
    l_bg: np.ndarray,
    y_display: np.ndarray,
    cfg: BARConfig,
) -> np.ndarray:
    """Estimate the water chromaticity from bright, low-gradient water pixels."""

    h, w = y_lin.shape
    ratio = y_lin / np.maximum(l_bg, 1e-4)

    smooth_y = _box_filter(y_display, 1)
    grad = _gradient_magnitude(smooth_y)
    grad_threshold = float(np.quantile(grad, cfg.bg_gradient_percentile))

    mask = (
        (ratio >= cfg.bg_ratio_min)
        & (ratio <= cfg.bg_ratio_max)
        & (grad <= grad_threshold)
    )

    min_count = max(256, int(0.005 * h * w))
    if int(mask.sum()) < min_count:
        # Relax the selection when the image is extremely dense or very dark.
        relaxed_threshold = float(np.quantile(grad, 0.85))
        mask = (
            (ratio >= 0.5)
            & (ratio <= cfg.bg_ratio_max)
            & (grad <= relaxed_threshold)
        )
    if int(mask.sum()) < min_count:
        mask = y_lin >= float(np.quantile(y_lin, 0.5))
    if int(mask.sum()) == 0:
        mask = np.ones((h, w), dtype=bool)

    indices = np.flatnonzero(mask)
    if indices.size > 400_000:
        step = int(np.ceil(indices.size / 400_000.0))
        indices = indices[::step]

    pixels = rgb_lin.reshape(-1, 3)[indices]
    median_rgb = np.median(pixels, axis=0).astype(np.float64)
    median_rgb = np.clip(median_rgb, 1e-5, None)
    med_luminance = float(np.dot(median_rgb, _LUMA))
    if med_luminance <= 1e-6:
        return np.ones(3, dtype=np.float32)

    water = (median_rgb / med_luminance).astype(np.float32)
    water = np.clip(water, 0.05, 8.0)
    return water


def _estimate_noise(luma_display: np.ndarray) -> float:
    """Robust noise estimate in display-luma units from flat regions."""

    highpass = luma_display - _box_filter(luma_display, 1)
    smooth = _box_filter(luma_display, 1)
    grad = _gradient_magnitude(smooth)

    threshold = float(np.quantile(grad, 0.5))
    flat = grad <= threshold
    values = highpass[flat]
    if values.size == 0:
        values = highpass.reshape(-1)

    med = float(np.median(values))
    mad = float(np.median(np.abs(values - med)))
    sigma = 1.4826 * mad
    return float(max(sigma, 1e-4))


def _soft_shrink(x: np.ndarray, threshold: float) -> np.ndarray:
    if threshold <= 0.0:
        return x
    return np.sign(x) * np.maximum(np.abs(x) - float(threshold), 0.0).astype(np.float32)


def _resolution_scale(h: int, w: int, cfg: BARConfig) -> float:
    return max(min(h, w) / float(cfg.reference_size), 1.0 / 8.0)


def _resolve_detail_radii(h: int, w: int, cfg: BARConfig) -> tuple[int, int]:
    scale = _resolution_scale(h, w, cfg)
    fine = max(1, int(round(cfg.fine_radius * scale)))
    middle = max(fine + 2, int(round(cfg.middle_radius * scale)))
    return fine, middle


# ---------------------------------------------------------------------------
# main algorithm
# ---------------------------------------------------------------------------


def enhance_float(rgb: np.ndarray, cfg: Optional[BARConfig] = None) -> np.ndarray:
    """Enhance a float sRGB image in [0, 1] with shape (H, W, 3)."""

    cfg = cfg or BARConfig()
    rgb = np.asarray(rgb, dtype=np.float32)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("rgb must have shape (H, W, 3)")
    if not np.isfinite(rgb).all():
        raise ValueError("rgb contains NaN or infinite values")

    rgb_display = np.clip(rgb, 0.0, 1.0)
    rgb_lin = _srgb_to_linear(rgb_display)
    y_lin = _luminance(rgb_lin)
    y_display = _luminance(rgb_display)

    # 1) smooth water-background brightness field
    l_bg = _estimate_background_luminance(y_lin, cfg)

    # 2) water chromaticity and partial white balance
    water = _estimate_water_color(rgb_lin, y_lin, l_bg, y_display, cfg)
    color_mean = float(np.exp(np.mean(np.log(water))))
    gains = (water / color_mean) ** (-cfg.kappa)
    gains = np.clip(gains, 1.0 / cfg.max_color_gain, cfg.max_color_gain).astype(
        np.float32
    )

    # 3) brightness target for the normalized background
    target = float(cfg.target_background_luminance)
    if cfg.avoid_darkening:
        target = max(target, float(np.median(l_bg)))
    target = float(np.clip(target, 1e-3, 0.92))

    background_after_wb = float(np.dot(water * gains, _LUMA))
    exposure = target / max(background_after_wb, 1e-6)

    normalized_lin = (
        rgb_lin
        * (exposure * gains)[None, None, :].astype(np.float32)
        / l_bg[..., None]
    )
    display = _linear_to_srgb(normalized_lin)
    luma = _luminance(display)

    # 4) noise-aware denoising and multi-scale local-mean detail decomposition
    noise_sigma = _estimate_noise(luma)
    if cfg.denoise_sigma_scale > 0.0:
        denoise_scale = _resolution_scale(rgb.shape[0], rgb.shape[1], cfg)
        denoise_radius = max(1, int(round(cfg.denoise_radius * denoise_scale)))
        denoise_eps = (cfg.denoise_sigma_scale * noise_sigma) ** 2
        luma_clean = _guided_filter(luma, luma, denoise_radius, denoise_eps)
    else:
        luma_clean = luma

    fine_radius, middle_radius = _resolve_detail_radii(rgb.shape[0], rgb.shape[1], cfg)
    # Local-mean bases are used intentionally: an edge-preserving guided base
    # would leave fish contours in the base layer, making the detail layer too
    # small to create visible local contrast. The moderate gains below keep the
    # resulting halos small; the noise gate handles the finest scales.
    base_fine = _box_filter(luma_clean, fine_radius)
    base_middle = _box_filter(luma_clean, middle_radius)
    detail_fine = luma_clean - base_fine
    detail_middle = base_fine - base_middle

    threshold = cfg.noise_gate * noise_sigma
    detail_fine = _soft_shrink(detail_fine, threshold)
    detail_middle = _soft_shrink(detail_middle, 0.25 * threshold)

    luma_out = (
        luma_clean
        + cfg.detail_gain_fine * detail_fine
        + cfg.detail_gain_middle * detail_middle
    )
    luma_out = np.clip(luma_out, 0.0, 1.0)

    ratio = luma_out / np.maximum(luma, 1e-4)
    enhanced = np.clip(display * ratio[..., None], 0.0, 1.0)

    if cfg.blend_strength < 1.0:
        enhanced = (
            cfg.blend_strength * enhanced
            + (1.0 - cfg.blend_strength) * rgb_display
        )

    return np.clip(enhanced, 0.0, 1.0).astype(np.float32)


class BAREnhancer:
    """Training-free Background-Anchored Retinex enhancer.

    Example
    -------
    >>> enhancer = BAREnhancer()
    >>> enhanced = enhancer.enhance(rgb_uint8)        # (H, W, 3) uint8
    >>> enhancer.enhance_file("input.jpg", "out.png")
    """

    def __init__(self, config: Optional[BARConfig] = None) -> None:
        self.config = config or BARConfig()

    def enhance(self, rgb: np.ndarray) -> np.ndarray:
        """Enhance an RGB uint8 image in HWC order and return RGB uint8."""

        rgb = np.asarray(rgb)
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("rgb must have shape (H, W, 3)")
        if rgb.dtype != np.uint8:
            raise TypeError("enhance() expects uint8 RGB input; use enhance_float() for floats")

        rgb_float = rgb.astype(np.float32) / 255.0
        out = enhance_float(rgb_float, self.config)
        return np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8)

    def enhance_file(self, input_path, output_path, **save_kwargs):
        """Enhance one image file and write the result to ``output_path``."""

        from .io_utils import load_rgb_image, save_rgb_image

        rgb = load_rgb_image(input_path)
        enhanced = self.enhance(rgb)
        save_rgb_image(enhanced, output_path, **save_kwargs)
        return output_path
