"""Configurable 3D ResUNet segmentation backbone (Worker 2) with I3D alignment & MC Dropout.

Supports ``in_channels`` in ``{1, 4, 5}``:
- ``1``: Branch A (text-only 3D Gaussian spatial prior)
- ``4``: Branch C (image-only baseline: T1, T1ce, T2, FLAIR)
- ``5``: Branch B (multimodal early fusion: T1, T1ce, T2, FLAIR, 3D Gaussian prior)

The encoder mirrors 2D ResNet-18 block names and channel widths ``(64, 64, 128, 256, 512)``
so ``src.models.i3d_inflation.inflate_resnet18_encoder_into_unet3d`` performs exact 1-to-1
kernel inflation from ``torchvision`` ResNet-18 weights.

Optional Conditional Instance Normalisation (CIN) can be enabled via ``use_cin=True``
and ``cond_dim > 0`` for modular multimodal conditioning ablations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

try:
    import torch
    import torch.nn.functional as F
    from torch import nn
except ImportError as exc:  # pragma: no cover - surfaced explicitly when torch is absent
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    _TORCH_IMPORT_ERROR: ImportError | None = exc
else:
    _TORCH_IMPORT_ERROR = None

NormType = Literal["instance", "group", "batch"]
ActivationType = Literal["sigmoid", "softmax"]

VALID_IN_CHANNELS: tuple[int, ...] = (1, 4, 5)
REQUIRED_SPATIAL_DIVISOR: int = 32
MIN_SPATIAL_SIZE: int = 64  # Keeps layer4 bottleneck >= 2x2x2 for InstanceNorm3d/BatchNorm3d.


def _require_torch() -> None:
    if _TORCH_IMPORT_ERROR is not None:
        raise ImportError(
            "PyTorch is required for ResUNet3D. Install it in your environment "
            "(e.g., pip install torch)."
        ) from _TORCH_IMPORT_ERROR


if _TORCH_IMPORT_ERROR is None:

    def _make_norm3d(num_channels: int, norm_type: NormType) -> nn.Module:
        if norm_type == "instance":
            return nn.InstanceNorm3d(num_channels, affine=True)
        if norm_type == "batch":
            return nn.BatchNorm3d(num_channels)
        if norm_type == "group":
            groups = 8
            while num_channels % groups != 0 and groups > 1:
                groups //= 2
            return nn.GroupNorm(num_groups=groups, num_channels=num_channels)
        raise ValueError(f"Unsupported norm_type: {norm_type!r}")


    class ConditionalInstanceNorm3d(nn.Module):
        """Conditional Instance Normalisation: ``(1 + gamma(z)) * IN(x) + beta(z)``."""

        def __init__(self, num_features: int, cond_dim: int) -> None:
            super().__init__()
            if cond_dim < 1:
                raise ValueError(f"cond_dim must be >= 1 for CIN, got {cond_dim}")
            self.norm = nn.InstanceNorm3d(num_features, affine=False)
            self.to_gamma = nn.Linear(cond_dim, num_features)
            self.to_beta = nn.Linear(cond_dim, num_features)
            # Zero-init keeps modulation as exact identity at step 0.
            nn.init.zeros_(self.to_gamma.weight)
            nn.init.zeros_(self.to_gamma.bias)
            nn.init.zeros_(self.to_beta.weight)
            nn.init.zeros_(self.to_beta.bias)

        def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
            if cond.ndim != 2 or cond.shape[0] != x.shape[0]:
                raise ValueError(
                    f"cond must have shape (B={x.shape[0]}, cond_dim), got {tuple(cond.shape)}"
                )
            h = self.norm(x)
            gamma = self.to_gamma(cond).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
            beta = self.to_beta(cond).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
            return (1.0 + gamma) * h + beta


    class BasicBlock3D(nn.Module):
        """ResNet-18 3D BasicBlock matching 2D ResNet-18 state dict naming."""

        def __init__(
            self,
            in_channels: int,
            out_channels: int,
            *,
            stride: int = 1,
            norm_type: NormType = "instance",
            dropout_p: float = 0.0,
        ) -> None:
            super().__init__()
            self.conv1 = nn.Conv3d(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                bias=False,
            )
            self.bn1 = _make_norm3d(out_channels, norm_type)
            self.relu = nn.ReLU(inplace=True)
            self.dropout = nn.Dropout3d(p=dropout_p) if dropout_p > 0.0 else nn.Identity()
            self.conv2 = nn.Conv3d(
                out_channels,
                out_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False,
            )
            self.bn2 = _make_norm3d(out_channels, norm_type)

            if stride != 1 or in_channels != out_channels:
                self.downsample: nn.Module | None = nn.Sequential(
                    nn.Conv3d(
                        in_channels,
                        out_channels,
                        kernel_size=1,
                        stride=stride,
                        bias=False,
                    ),
                    _make_norm3d(out_channels, norm_type),
                )
            else:
                self.downsample = None

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            identity = x
            out = self.relu(self.bn1(self.conv1(x)))
            out = self.dropout(out)
            out = self.bn2(self.conv2(out))
            if self.downsample is not None:
                identity = self.downsample(x)
            out = self.relu(out + identity)
            return out


    class DecoderBlock3D(nn.Module):
        """Trilinear upsample + skip concatenation + two 3x3x3 conv layers (+ optional CIN)."""

        def __init__(
            self,
            in_channels: int,
            skip_channels: int,
            out_channels: int,
            *,
            norm_type: NormType = "instance",
            dropout_p: float = 0.2,
            use_cin: bool = False,
            cond_dim: int = 0,
        ) -> None:
            super().__init__()
            merged_ch = in_channels + skip_channels
            self.use_cin = use_cin
            self.conv1 = nn.Conv3d(merged_ch, out_channels, kernel_size=3, padding=1, bias=False)
            self.norm1: nn.Module = (
                ConditionalInstanceNorm3d(out_channels, cond_dim)
                if use_cin
                else _make_norm3d(out_channels, norm_type)
            )
            self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
            self.norm2: nn.Module = (
                ConditionalInstanceNorm3d(out_channels, cond_dim)
                if use_cin
                else _make_norm3d(out_channels, norm_type)
            )
            self.relu = nn.ReLU(inplace=True)
            self.dropout = nn.Dropout3d(p=dropout_p) if dropout_p > 0.0 else nn.Identity()

        def forward(
            self,
            x: torch.Tensor,
            skip: torch.Tensor | None = None,
            cond: torch.Tensor | None = None,
        ) -> torch.Tensor:
            if skip is not None:
                up = F.interpolate(
                    x, size=skip.shape[2:], mode="trilinear", align_corners=False
                )
                h = torch.cat([up, skip], dim=1)
            else:
                h = F.interpolate(
                    x, scale_factor=2.0, mode="trilinear", align_corners=False
                )

            h = self.conv1(h)
            if self.use_cin:
                assert cond is not None
                h = self.norm1(h, cond)
            else:
                h = self.norm1(h)
            h = self.relu(h)
            h = self.dropout(h)

            h = self.conv2(h)
            if self.use_cin:
                assert cond is not None
                h = self.norm2(h, cond)
            else:
                h = self.norm2(h)
            h = self.relu(h)
            return h


    @dataclass(frozen=True, slots=True)
    class MCDropoutOutput:
        """Uncertainty summary returned by ``ResUNet3D.mc_dropout_predict``."""

        mean_prob: torch.Tensor
        variance: torch.Tensor
        predictive_entropy: torch.Tensor
        n_samples: int


    class ResUNet3D(nn.Module):
        """ResNet-18-aligned 3D U-Net with MC Dropout and optional CIN conditioning."""

        def __init__(
            self,
            in_channels: int = 4,
            out_channels: int = 1,
            *,
            norm_type: NormType = "instance",
            dropout_p: float = 0.2,
            use_cin: bool = False,
            cond_dim: int = 0,
        ) -> None:
            super().__init__()
            if in_channels not in VALID_IN_CHANNELS:
                raise ValueError(
                    f"in_channels must be one of {VALID_IN_CHANNELS} "
                    f"(Branch A=1, Branch C=4, Branch B=5), got {in_channels}"
                )
            if out_channels < 1:
                raise ValueError(f"out_channels must be >= 1, got {out_channels}")
            if not (0.0 <= float(dropout_p) < 1.0):
                raise ValueError(f"dropout_p must be in [0, 1), got {dropout_p}")
            if use_cin and cond_dim < 1:
                raise ValueError("use_cin=True requires cond_dim >= 1")
            if not use_cin and cond_dim != 0:
                raise ValueError("cond_dim must be 0 when use_cin=False")

            self.in_channels = int(in_channels)
            self.out_channels = int(out_channels)
            self.norm_type: NormType = norm_type
            self.dropout_p = float(dropout_p)
            self.use_cin = bool(use_cin)
            self.cond_dim = int(cond_dim)

            # ResNet-18-aligned 3D encoder (total stride 32).
            self.stem_conv = nn.Conv3d(
                self.in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
            )
            self.stem_norm = _make_norm3d(64, norm_type)
            self.stem_relu = nn.ReLU(inplace=True)
            self.maxpool = nn.MaxPool3d(kernel_size=3, stride=2, padding=1)

            self.layer1 = nn.Sequential(
                BasicBlock3D(64, 64, stride=1, norm_type=norm_type, dropout_p=0.0),
                BasicBlock3D(64, 64, stride=1, norm_type=norm_type, dropout_p=dropout_p),
            )
            self.layer2 = nn.Sequential(
                BasicBlock3D(64, 128, stride=2, norm_type=norm_type, dropout_p=0.0),
                BasicBlock3D(128, 128, stride=1, norm_type=norm_type, dropout_p=dropout_p),
            )
            self.layer3 = nn.Sequential(
                BasicBlock3D(128, 256, stride=2, norm_type=norm_type, dropout_p=0.0),
                BasicBlock3D(256, 256, stride=1, norm_type=norm_type, dropout_p=dropout_p),
            )
            self.layer4 = nn.Sequential(
                BasicBlock3D(256, 512, stride=2, norm_type=norm_type, dropout_p=0.0),
                BasicBlock3D(512, 512, stride=1, norm_type=norm_type, dropout_p=dropout_p),
            )

            # Decoder back to exact input spatial resolution.
            self.dec4 = DecoderBlock3D(
                512, 256, 256, norm_type=norm_type, dropout_p=dropout_p, use_cin=use_cin, cond_dim=cond_dim
            )
            self.dec3 = DecoderBlock3D(
                256, 128, 128, norm_type=norm_type, dropout_p=dropout_p, use_cin=use_cin, cond_dim=cond_dim
            )
            self.dec2 = DecoderBlock3D(
                128, 64, 64, norm_type=norm_type, dropout_p=dropout_p, use_cin=use_cin, cond_dim=cond_dim
            )
            self.dec1 = DecoderBlock3D(
                64, 64, 64, norm_type=norm_type, dropout_p=dropout_p, use_cin=use_cin, cond_dim=cond_dim
            )
            self.final_up = DecoderBlock3D(
                64, 0, 32, norm_type=norm_type, dropout_p=dropout_p, use_cin=use_cin, cond_dim=cond_dim
            )
            self.head = nn.Conv3d(32, self.out_channels, kernel_size=1)

        def forward(
            self,
            x: torch.Tensor,
            cond: torch.Tensor | None = None,
        ) -> torch.Tensor:
            """Return raw segmentation logits with shape ``(B, out_channels, D, H, W)``."""
            if x.ndim != 5:
                raise ValueError(
                    f"Input tensor must be 5D (B, C, D, H, W), got shape {tuple(x.shape)}"
                )
            if int(x.shape[1]) != self.in_channels:
                raise ValueError(
                    f"Expected {self.in_channels} input channels, got {int(x.shape[1])}"
                )
            for axis, dim in enumerate(x.shape[2:]):
                size = int(dim)
                if size < MIN_SPATIAL_SIZE or size % REQUIRED_SPATIAL_DIVISOR != 0:
                    raise ValueError(
                        f"Spatial dim {axis} must be >= {MIN_SPATIAL_SIZE} and "
                        f"divisible by {REQUIRED_SPATIAL_DIVISOR}, got {size} "
                        f"(full shape {tuple(x.shape)})"
                    )
            if self.use_cin and cond is None:
                raise ValueError("Model configured with use_cin=True requires a 'cond' tensor")
            if not self.use_cin and cond is not None:
                raise ValueError("Model configured with use_cin=False does not accept 'cond'")

            s1 = self.stem_relu(self.stem_norm(self.stem_conv(x)))  # /2
            s2 = self.layer1(self.maxpool(s1))  # /4
            s3 = self.layer2(s2)  # /8
            s4 = self.layer3(s3)  # /16
            bottleneck = self.layer4(s4)  # /32

            d4 = self.dec4(bottleneck, s4, cond=cond)  # /16
            d3 = self.dec3(d4, s3, cond=cond)  # /8
            d2 = self.dec2(d3, s2, cond=cond)  # /4
            d1 = self.dec1(d2, s1, cond=cond)  # /2
            d0 = self.final_up(d1, skip=None, cond=cond)  # /1
            logits = self.head(d0)

            expected_shape = (int(x.shape[0]), self.out_channels, *tuple(int(d) for d in x.shape[2:]))
            if tuple(logits.shape) != expected_shape:
                raise AssertionError(
                    f"Output logits shape {tuple(logits.shape)} != expected {expected_shape}"
                )
            return logits

        def enable_mc_dropout(self) -> int:
            """Set ONLY dropout layers to train mode while keeping all other layers in eval mode."""
            self.eval()
            count = 0
            for module in self.modules():
                if isinstance(module, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
                    module.train()
                    count += 1
            return count

        def mc_dropout_predict(
            self,
            x: torch.Tensor,
            *,
            n_samples: int = 10,
            cond: torch.Tensor | None = None,
            activation: ActivationType = "sigmoid",
            seed: int | None = None,
        ) -> MCDropoutOutput:
            """Run ``n_samples`` stochastic forward passes for voxel-wise epistemic uncertainty."""
            if self.dropout_p <= 0.0:
                raise ValueError("mc_dropout_predict requires dropout_p > 0.0")
            if isinstance(n_samples, bool) or n_samples < 2:
                raise ValueError(f"n_samples must be an integer >= 2, got {n_samples!r}")
            if activation not in ("sigmoid", "softmax"):
                raise ValueError(f"activation must be 'sigmoid' or 'softmax', got {activation!r}")

            prior_training = {name: mod.training for name, mod in self.named_modules()}
            devices = [x.device] if x.is_cuda else []
            try:
                enabled = self.enable_mc_dropout()
                if enabled == 0:
                    raise RuntimeError("No dropout modules found inside ResUNet3D")

                probs_list: list[torch.Tensor] = []
                with torch.no_grad():
                    with torch.random.fork_rng(devices=devices, enabled=(seed is not None)):
                        if seed is not None:
                            torch.manual_seed(int(seed))
                            if x.is_cuda:
                                torch.cuda.manual_seed_all(int(seed))
                        for _ in range(n_samples):
                            logits = self.forward(x, cond=cond)
                            if activation == "sigmoid":
                                probs = torch.sigmoid(logits)
                            else:
                                probs = torch.softmax(logits, dim=1)
                            probs_list.append(probs.float())

                stacked = torch.stack(probs_list, dim=0)  # (T, B, C, D, H, W)
                mean_prob = stacked.mean(dim=0)
                variance = stacked.var(dim=0, unbiased=False)

                eps = 1e-7
                p_clamped = mean_prob.clamp(min=eps, max=1.0 - eps)
                if activation == "sigmoid":
                    entropy = -(
                        p_clamped * torch.log(p_clamped)
                        + (1.0 - p_clamped) * torch.log(1.0 - p_clamped)
                    )
                else:
                    entropy = -(p_clamped * torch.log(p_clamped)).sum(dim=1, keepdim=True)

                return MCDropoutOutput(
                    mean_prob=mean_prob,
                    variance=variance,
                    predictive_entropy=entropy,
                    n_samples=n_samples,
                )
            finally:
                for name, mod in self.named_modules():
                    mod.training = prior_training[name]

        def count_parameters(self, *, trainable_only: bool = False) -> int:
            """Return total (or trainable-only) scalar parameter count."""
            if trainable_only:
                return sum(p.numel() for p in self.parameters() if p.requires_grad)
            return sum(p.numel() for p in self.parameters())

else:

    class ResUNet3D:  # type: ignore[no-redef]
        def __init__(self, *args: object, **kwargs: object) -> None:
            _require_torch()
