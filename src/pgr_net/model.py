"""PGR-Net: a lightweight prior-guided residual U-Net for BAR output.

The network receives the original image and its training-free BAR base and
predicts a residual:

    J = clamp(BAR(I) + PGRNet(I, BAR(I)), 0, 1)

The last convolution is zero-initialised, so an untrained network is exactly
the BAR baseline.  There is no BatchNorm, hence inference works with any image
size and with batch size one.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class PGRConfig:
    """Architecture settings that are stored inside every checkpoint."""

    base_width: int = 16
    depths: tuple[int, ...] = (2, 2, 2, 2)
    dropout: float = 0.0
    # 0 selects the original, unrestricted 3-channel head for v1 checkpoints.
    residual_limit: float = 0.25

    def __post_init__(self) -> None:
        self.depths = tuple(int(d) for d in self.depths)
        if self.base_width < 1:
            raise ValueError("base_width must be >= 1")
        if len(self.depths) < 2:
            raise ValueError("depths must contain at least two U-Net levels")
        if any(depth < 1 for depth in self.depths):
            raise ValueError("each depth must be >= 1")
        if not (0.0 <= float(self.dropout) < 1.0):
            raise ValueError("dropout must be in [0, 1)")
        if not 0.0 <= self.residual_limit <= 1.0:
            raise ValueError("residual_limit must be in [0, 1]")


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


class LayerNorm2d(nn.Module):
    """LayerNorm over the channel dimension for (B, C, H, W) tensors."""

    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=1, keepdim=True)
        y = (x - mean) / torch.sqrt(var + self.eps)
        return y * self.weight[None, :, None, None] + self.bias[None, :, None, None]


class SimpleGate(nn.Module):
    """Split channels in half and multiply the two halves."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class SimplifiedChannelAttention(nn.Module):
    """Global channel gate used in NAFNet-style blocks."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv2d(channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(self.conv(self.pool(x)))


class GatedBlock(nn.Module):
    """Pre-norm gated residual block with a small FFN."""

    def __init__(self, channels: int, dropout: float = 0.0) -> None:
        super().__init__()
        hidden = channels * 2

        self.norm1 = LayerNorm2d(channels)
        self.pw1 = nn.Conv2d(channels, hidden, 1)
        self.dw = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden)
        self.gate = SimpleGate()
        self.sca = SimplifiedChannelAttention(channels)
        self.pw2 = nn.Conv2d(channels, channels, 1)
        self.drop1 = nn.Dropout2d(dropout) if dropout > 0.0 else nn.Identity()

        self.norm2 = LayerNorm2d(channels)
        self.ffn1 = nn.Conv2d(channels, hidden, 1)
        self.act = nn.GELU()
        self.ffn2 = nn.Conv2d(hidden, channels, 1)
        self.drop2 = nn.Dropout2d(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.norm1(x)
        y = self.pw2(self.sca(self.gate(self.dw(self.pw1(y)))))
        x = x + self.drop1(y)

        y = self.ffn2(self.act(self.ffn1(self.norm2(x))))
        return x + self.drop2(y)


class PGRNet(nn.Module):
    """Lightweight four-level U-Net predicting a residual over the BAR base."""

    def __init__(self, config: PGRConfig | None = None) -> None:
        super().__init__()
        self.config = config or PGRConfig()
        levels = len(self.config.depths)
        channels = [self.config.base_width * (2**i) for i in range(levels)]

        self.gated = self.config.residual_limit > 0
        self.stem = nn.Conv2d(9 if self.gated else 6, channels[0], 3, padding=1)
        self.encoders = nn.ModuleList(
            [
                nn.Sequential(
                    *[
                        GatedBlock(channels[i], dropout=self.config.dropout)
                        for _ in range(self.config.depths[i])
                    ]
                )
                for i in range(levels)
            ]
        )
        self.downs = nn.ModuleList(
            [
                nn.Conv2d(channels[i], channels[i + 1], 3, stride=2, padding=1)
                for i in range(levels - 1)
            ]
        )

        self.fusions = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for i in range(levels - 2, -1, -1):
            self.fusions.append(nn.Conv2d(channels[i + 1] + channels[i], channels[i], 1))
            self.decoders.append(
                nn.Sequential(
                    *[
                        GatedBlock(channels[i], dropout=self.config.dropout)
                        for _ in range(self.config.depths[i])
                    ]
                )
            )

        self.head = nn.Conv2d(channels[0], 4 if self.gated else 3, 3, padding=1)
        if self.gated:
            self.output_norm = LayerNorm2d(channels[0])

        self._initialize_weights()
        # An untrained PGR-Net must reduce exactly to the training-free BAR base.
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def _initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, a=0.0, mode="fan_in", nonlinearity="relu"
                )
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, raw: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
        """Return the residual ``J - base`` for a batch of ``[0, 1]`` images."""

        if raw.shape != base.shape:
            raise ValueError(f"raw/base shape mismatch: {tuple(raw.shape)} vs {tuple(base.shape)}")
        if raw.ndim != 4 or raw.shape[1] != 3:
            raise ValueError("raw and base must have shape (B, 3, H, W)")

        # The absolute change map exposes where BAR has already made a large edit.
        inputs = [raw, base, (base - raw).abs()] if self.gated else [raw, base]
        x = self.stem(torch.cat(inputs, dim=1))
        skips: list[torch.Tensor] = []

        for level in range(len(self.encoders)):
            x = self.encoders[level](x)
            if level < len(self.encoders) - 1:
                skips.append(x)
                x = self.downs[level](x)

        for decoder_index, fusion in enumerate(self.fusions):
            skip_level = len(self.encoders) - 2 - decoder_index
            skip = skips[skip_level]
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = fusion(torch.cat([x, skip], dim=1))
            x = self.decoders[decoder_index](x)

        if not self.gated:
            return self.head(x)
        delta, gate = self.head(self.output_norm(x)).split([3, 1], dim=1)
        return self.config.residual_limit * delta.tanh() * gate.sigmoid()

    def reconstruct(self, raw: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
        """Return the final image ``clamp(base + residual, 0, 1)``."""

        return torch.clamp(base + self.forward(raw, base), 0.0, 1.0)


def load_model_config(config_dict: dict) -> PGRConfig:
    """Recreate a PGRConfig from the plain dictionary stored in a checkpoint."""

    allowed = {"base_width", "depths", "dropout", "residual_limit"}
    if not isinstance(config_dict, dict):
        raise ValueError("model_config in checkpoint is not a dictionary")
    unknown = set(config_dict) - allowed
    if unknown:
        raise ValueError(f"unknown model config keys: {sorted(unknown)}")
    values = dict(config_dict)
    values.setdefault("base_width", 32)
    values.setdefault("residual_limit", 0.0)
    if "depths" in values:
        values["depths"] = tuple(values["depths"])
    return PGRConfig(**values)
