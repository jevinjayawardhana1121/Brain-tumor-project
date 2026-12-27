"""I3D 2D-to-3D weight inflation for initializing the 3D U-Net encoder from ResNet-18.

Implements kernel inflation along the depth axis (Carreira & Zisserman, CVPR 2017)
with explicit scaling modes:
- ``"mean"`` (default, standard I3D): repeat along depth and divide by ``K_d``.
  Preserves exact activation magnitude when depth slices are identical.
- ``"sqrt"`` (variance-preserving for i.i.d. depth slices): repeat along depth and
  divide by ``sqrt(K_d)``.
- ``"center"`` (central-slice baseline): place the 2D kernel at ``d = K_d // 2``
  and zeros elsewhere (requires odd ``K_d``).

For ``conv1`` input-channel adaptation (RGB 3 channels -> BraTS 1, 4, or 5 channels):
- ``"mean"``: compute the channel sum across the 3 source channels and distribute
  uniformly as ``sum_c(w_c) / target_in_channels``, preserving exact constant-input
  activation magnitude across all target channel counts.
- ``"sqrt"``: rescale uniformly adapted kernels by ``sqrt(src_in_channels / target_in_channels)``
  to preserve output variance for i.i.d. unit-variance input channels.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Literal, Mapping

try:
    import torch
    from torch import nn
except ImportError as exc:  # pragma: no cover - surfaced explicitly when torch is absent
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    _TORCH_IMPORT_ERROR: ImportError | None = exc
else:
    _TORCH_IMPORT_ERROR = None

InflationScaling = Literal["mean", "sqrt", "center"]
VALID_SCALINGS: tuple[InflationScaling, ...] = ("mean", "sqrt", "center")


def _require_torch() -> None:
    if _TORCH_IMPORT_ERROR is not None:
        raise ImportError(
            "PyTorch is required for I3D weight inflation. "
            "Install it in your environment (e.g., pip install torch)."
        ) from _TORCH_IMPORT_ERROR


@dataclass(frozen=True, slots=True)
class InflatedLayerRecord:
    """Audit entry for a single inflated 2D-to-3D parameter tensor."""

    source_key: str
    target_key: str
    source_shape: tuple[int, ...]
    target_shape: tuple[int, ...]
    scaling: str
    sum_ratio: float
    l2_ratio: float


@dataclass(frozen=True, slots=True)
class InflationReport:
    """Full reproducibility report returned by ``inflate_resnet18_encoder_into_unet3d``."""

    scaling: InflationScaling
    target_in_channels: int
    inflated_layers: tuple[InflatedLayerRecord, ...]
    copied_norm_params: tuple[str, ...]
    skipped_source_keys: tuple[str, ...]
    missing_encoder_keys: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "scaling": self.scaling,
            "target_in_channels": self.target_in_channels,
            "inflated_count": len(self.inflated_layers),
            "copied_norm_count": len(self.copied_norm_params),
            "skipped_source_keys": list(self.skipped_source_keys),
            "missing_encoder_keys": list(self.missing_encoder_keys),
            "inflated_layers": [asdict(rec) for rec in self.inflated_layers],
            "copied_norm_params": list(self.copied_norm_params),
        }


def inflate_conv2d_to_conv3d(
    weight_2d: torch.Tensor,
    depth_kernel_size: int,
    *,
    target_in_channels: int | None = None,
    scaling: InflationScaling = "mean",
) -> torch.Tensor:
    """Inflate a 2D convolution kernel ``(C_out, C_in, K_h, K_w)`` to 3D ``(C_out, C_in', K_d, K_h, K_w)``."""
    _require_torch()
    if weight_2d.ndim != 4:
        raise ValueError(
            f"weight_2d must have shape (C_out, C_in, K_h, K_w), got {tuple(weight_2d.shape)}"
        )
    if isinstance(depth_kernel_size, bool) or not isinstance(depth_kernel_size, int) or depth_kernel_size < 1:
        raise ValueError(
            f"depth_kernel_size must be a positive integer, got {depth_kernel_size!r}"
        )
    if scaling not in VALID_SCALINGS:
        raise ValueError(f"scaling must be one of {VALID_SCALINGS}, got {scaling!r}")
    if scaling == "center" and depth_kernel_size % 2 == 0:
        raise ValueError(
            f"scaling='center' requires an odd depth_kernel_size, got {depth_kernel_size}"
        )
    if not torch.isfinite(weight_2d).all():
        raise ValueError("weight_2d contains non-finite values (NaN/Inf)")

    src_out, src_in, k_h, k_w = weight_2d.shape
    w = weight_2d.detach().clone()

    # 1. Adapt input channels if needed (e.g., ResNet-18 RGB=3 -> BraTS 1, 4, or 5).
    eff_in = src_in if target_in_channels is None else int(target_in_channels)
    if eff_in < 1:
        raise ValueError(f"target_in_channels must be >= 1, got {eff_in}")
    if eff_in != src_in:
        channel_sum = w.sum(dim=1, keepdim=True)  # (C_out, 1, K_h, K_w)
        if scaling == "sqrt":
            # Preserves expected variance across i.i.d. channels: E[sum w'^2] == E[sum w^2].
            w = (channel_sum / math.sqrt(float(eff_in))).repeat(1, eff_in, 1, 1)
        else:
            # Preserves exact constant-channel response sum_c(w'_c) == sum_c(w_c).
            w = (channel_sum / float(eff_in)).repeat(1, eff_in, 1, 1)

    # 2. Inflate along the depth axis (dim=2).
    if scaling == "mean":
        w3d = w.unsqueeze(2).repeat(1, 1, depth_kernel_size, 1, 1) / float(depth_kernel_size)
    elif scaling == "sqrt":
        w3d = w.unsqueeze(2).repeat(1, 1, depth_kernel_size, 1, 1) / math.sqrt(
            float(depth_kernel_size)
        )
    else:  # "center"
        w3d = torch.zeros(
            (src_out, eff_in, depth_kernel_size, k_h, k_w),
            dtype=w.dtype,
            device=w.device,
        )
        w3d[:, :, depth_kernel_size // 2, :, :] = w

    expected_shape = (src_out, eff_in, depth_kernel_size, k_h, k_w)
    if tuple(w3d.shape) != expected_shape:
        raise AssertionError(f"Inflated tensor shape {tuple(w3d.shape)} != {expected_shape}")
    if not torch.isfinite(w3d).all():
        raise AssertionError("Inflated 3D kernel contains non-finite values")
    return w3d


def build_resnet18_2d_to_unet3d_conv_map() -> dict[str, str]:
    """Return exact 1-to-1 parameter key mapping from torchvision ResNet-18 to ``ResUNet3D``."""
    mapping: dict[str, str] = {"conv1.weight": "stem_conv.weight"}
    downsample_blocks = {"layer2.0", "layer3.0", "layer4.0"}
    for layer_idx in range(1, 5):
        for block_idx in range(2):
            prefix = f"layer{layer_idx}.{block_idx}"
            mapping[f"{prefix}.conv1.weight"] = f"{prefix}.conv1.weight"
            mapping[f"{prefix}.conv2.weight"] = f"{prefix}.conv2.weight"
            if prefix in downsample_blocks:
                mapping[f"{prefix}.downsample.0.weight"] = f"{prefix}.downsample.0.weight"
    return mapping


def _build_norm_param_map() -> dict[str, str]:
    mapping: dict[str, str] = {}
    for suffix in ("weight", "bias", "running_mean", "running_var"):
        mapping[f"bn1.{suffix}"] = f"stem_norm.{suffix}"
    downsample_blocks = {"layer2.0", "layer3.0", "layer4.0"}
    for layer_idx in range(1, 5):
        for block_idx in range(2):
            prefix = f"layer{layer_idx}.{block_idx}"
            for norm_name in ("bn1", "bn2"):
                for suffix in ("weight", "bias", "running_mean", "running_var"):
                    mapping[f"{prefix}.{norm_name}.{suffix}"] = (
                        f"{prefix}.{norm_name}.{suffix}"
                    )
            if prefix in downsample_blocks:
                for suffix in ("weight", "bias", "running_mean", "running_var"):
                    mapping[f"{prefix}.downsample.1.{suffix}"] = (
                        f"{prefix}.downsample.1.{suffix}"
                    )
    return mapping


def inflate_resnet18_encoder_into_unet3d(
    model: nn.Module,
    resnet18_state_dict: Mapping[str, torch.Tensor],
    *,
    scaling: InflationScaling = "mean",
    copy_norm_params: bool = True,
) -> InflationReport:
    """Inflate 2D ResNet-18 weights into a ``ResUNet3D`` encoder in place with full checks."""
    _require_torch()
    if not hasattr(model, "in_channels"):
        raise ValueError("Target model must expose an 'in_channels' attribute")
    target_in_channels = int(model.in_channels)

    conv_map = build_resnet18_2d_to_unet3d_conv_map()
    norm_map = _build_norm_param_map()
    target_state = model.state_dict()

    inflated_records: list[InflatedLayerRecord] = []
    copied_norms: list[str] = []
    skipped_keys: list[str] = []
    missing_keys: list[str] = []

    with torch.no_grad():
        for src_key, dst_key in conv_map.items():
            if src_key not in resnet18_state_dict:
                missing_keys.append(src_key)
                continue
            if dst_key not in target_state:
                raise KeyError(
                    f"Target model is missing expected encoder parameter {dst_key!r} "
                    f"(mapped from {src_key!r})"
                )
            src_w = resnet18_state_dict[src_key]
            dst_param = target_state[dst_key]
            if dst_param.ndim != 5:
                raise ValueError(
                    f"Expected 5D conv3d target tensor for {dst_key!r}, got {tuple(dst_param.shape)}"
                )
            k_d = int(dst_param.shape[2])
            if int(src_w.shape[0]) != int(dst_param.shape[0]) or tuple(src_w.shape[2:]) != tuple(
                dst_param.shape[3:]
            ):
                raise ValueError(
                    f"Incompatible conv shapes for {src_key!r} -> {dst_key!r}: "
                    f"src={tuple(src_w.shape)}, dst={tuple(dst_param.shape)}"
                )

            in_ch_override = target_in_channels if src_key == "conv1.weight" else None
            if src_key != "conv1.weight" and int(src_w.shape[1]) != int(dst_param.shape[1]):
                raise ValueError(
                    f"Input channel mismatch for {src_key!r} -> {dst_key!r}: "
                    f"src={int(src_w.shape[1])}, dst={int(dst_param.shape[1])}"
                )

            inflated = inflate_conv2d_to_conv3d(
                src_w,
                depth_kernel_size=k_d,
                target_in_channels=in_ch_override,
                scaling=scaling,
            )
            dst_param.copy_(inflated.to(device=dst_param.device, dtype=dst_param.dtype))

            src_sum = float(src_w.detach().double().sum().item())
            dst_sum = float(inflated.detach().double().sum().item())
            sum_ratio = (dst_sum / src_sum) if abs(src_sum) > 1e-12 else float("nan")
            src_l2 = float(src_w.detach().double().norm().item())
            dst_l2 = float(inflated.detach().double().norm().item())
            l2_ratio = (dst_l2 / src_l2) if src_l2 > 1e-12 else float("nan")

            inflated_records.append(
                InflatedLayerRecord(
                    source_key=src_key,
                    target_key=dst_key,
                    source_shape=tuple(int(d) for d in src_w.shape),
                    target_shape=tuple(int(d) for d in dst_param.shape),
                    scaling=scaling,
                    sum_ratio=sum_ratio,
                    l2_ratio=l2_ratio,
                )
            )

        if copy_norm_params:
            for src_key, dst_key in norm_map.items():
                if src_key not in resnet18_state_dict:
                    continue
                if dst_key not in target_state:
                    skipped_keys.append(src_key)
                    continue
                src_t = resnet18_state_dict[src_key]
                dst_t = target_state[dst_key]
                if tuple(src_t.shape) != tuple(dst_t.shape):
                    skipped_keys.append(src_key)
                    continue
                dst_t.copy_(src_t.to(device=dst_t.device, dtype=dst_t.dtype))
                copied_norms.append(f"{src_key}->{dst_key}")

        used_src = set(conv_map.keys()) | ({k.split("->")[0] for k in copied_norms})
        for key in sorted(resnet18_state_dict.keys()):
            if key not in used_src and key not in skipped_keys:
                skipped_keys.append(key)

    return InflationReport(
        scaling=scaling,
        target_in_channels=target_in_channels,
        inflated_layers=tuple(inflated_records),
        copied_norm_params=tuple(copied_norms),
        skipped_source_keys=tuple(sorted(set(skipped_keys))),
        missing_encoder_keys=tuple(missing_keys),
    )


def make_synthetic_resnet18_state_dict(
    *,
    seed: int = 0,
    dtype: torch.dtype | None = None,
) -> dict[str, torch.Tensor]:
    """Generate a deterministic ResNet-18-shaped 2D state dict for offline testing."""
    _require_torch()
    gen = torch.Generator().manual_seed(seed)
    dt = torch.float32 if dtype is None else dtype

    def _conv(out_c: int, in_c: int, k: int) -> torch.Tensor:
        std = math.sqrt(2.0 / float(out_c * k * k))
        return torch.randn((out_c, in_c, k, k), generator=gen, dtype=dt) * std

    sd: dict[str, torch.Tensor] = {
        "conv1.weight": _conv(64, 3, 7),
        "bn1.weight": torch.ones(64, dtype=dt),
        "bn1.bias": torch.zeros(64, dtype=dt),
        "bn1.running_mean": torch.zeros(64, dtype=dt),
        "bn1.running_var": torch.ones(64, dtype=dt),
        "fc.weight": torch.randn((1000, 512), generator=gen, dtype=dt) * 0.01,
        "fc.bias": torch.zeros(1000, dtype=dt),
    }

    configs = (
        ("layer1", 64, 64),
        ("layer2", 64, 128),
        ("layer3", 128, 256),
        ("layer4", 256, 512),
    )
    for layer_name, in_c, out_c in configs:
        for block_idx in range(2):
            prefix = f"{layer_name}.{block_idx}"
            b_in = in_c if block_idx == 0 else out_c
            sd[f"{prefix}.conv1.weight"] = _conv(out_c, b_in, 3)
            sd[f"{prefix}.bn1.weight"] = torch.ones(out_c, dtype=dt)
            sd[f"{prefix}.bn1.bias"] = torch.zeros(out_c, dtype=dt)
            sd[f"{prefix}.bn1.running_mean"] = torch.zeros(out_c, dtype=dt)
            sd[f"{prefix}.bn1.running_var"] = torch.ones(out_c, dtype=dt)
            sd[f"{prefix}.conv2.weight"] = _conv(out_c, out_c, 3)
            sd[f"{prefix}.bn2.weight"] = torch.ones(out_c, dtype=dt)
            sd[f"{prefix}.bn2.bias"] = torch.zeros(out_c, dtype=dt)
            sd[f"{prefix}.bn2.running_mean"] = torch.zeros(out_c, dtype=dt)
            sd[f"{prefix}.bn2.running_var"] = torch.ones(out_c, dtype=dt)
            if block_idx == 0 and in_c != out_c:
                sd[f"{prefix}.downsample.0.weight"] = _conv(out_c, in_c, 1)
                sd[f"{prefix}.downsample.1.weight"] = torch.ones(out_c, dtype=dt)
                sd[f"{prefix}.downsample.1.bias"] = torch.zeros(out_c, dtype=dt)
                sd[f"{prefix}.downsample.1.running_mean"] = torch.zeros(out_c, dtype=dt)
                sd[f"{prefix}.downsample.1.running_var"] = torch.ones(out_c, dtype=dt)
    return sd
