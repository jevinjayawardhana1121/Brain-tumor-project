"""Single-case forward/backward VRAM profiler for Worker 2 ``ResUNet3D``.

Reports exact CUDA peak memory allocated/reserved when a GPU is available, and
emits a clear fallback report (CPU RSS delta + analytical fp32 parameter/AdamW
memory footprint + timing) when run on CPU or when VRAM is constrained.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Sequence

import psutil


def _estimate_model_state_bytes(num_params: int) -> dict[str, float]:
    """Estimate parameter, gradient, and AdamW state bytes in float32 (MiB)."""
    bytes_per_param = 4.0
    params_mib = num_params * bytes_per_param / (1024.0 ** 2)
    grads_mib = params_mib
    adamw_states_mib = 2.0 * params_mib  # exp_avg + exp_avg_sq
    return {
        "params_fp32_mib": round(params_mib, 2),
        "grads_fp32_mib": round(grads_mib, 2),
        "adamw_states_fp32_mib": round(adamw_states_mib, 2),
        "total_static_training_fp32_mib": round(params_mib + grads_mib + adamw_states_mib, 2),
    }


def profile_single_case(
    *,
    in_channels: int = 5,
    out_channels: int = 1,
    batch_size: int = 1,
    spatial_shape: tuple[int, int, int] = (128, 128, 128),
    dropout_p: float = 0.2,
    use_cin: bool = False,
    cond_dim: int = 0,
    amp: bool = False,
    device_pref: str = "auto",
) -> dict[str, object]:
    """Run one synthetic forward + backward + AdamW step and return memory/timing stats."""
    try:
        import torch
        from torch import nn
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required to run scripts/profile_vram.py. "
            "Install it in your environment (e.g., pip install torch)."
        ) from exc

    from src.models.unet3d import ResUNet3D

    if device_pref == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif device_pref == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "Requested --device cuda, but CUDA is not available in this PyTorch environment."
            )
        device = torch.device("cuda")
    elif device_pref == "cpu":
        device = torch.device("cpu")
    else:
        raise ValueError(f"Unsupported device option: {device_pref!r}")

    effective_cond_dim = cond_dim if use_cin else 0
    if use_cin and effective_cond_dim < 1:
        effective_cond_dim = 16

    model = ResUNet3D(
        in_channels=in_channels,
        out_channels=out_channels,
        dropout_p=dropout_p,
        use_cin=use_cin,
        cond_dim=effective_cond_dim,
    ).to(device)
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    criterion = nn.BCEWithLogitsLoss()
    num_params = model.count_parameters(trainable_only=True)
    static_est = _estimate_model_state_bytes(num_params)

    proc = psutil.Process()
    rss_before_mib = proc.memory_info().rss / (1024.0 ** 2)

    report: dict[str, object] = {
        "device": str(device),
        "cuda_available": bool(torch.cuda.is_available()),
        "in_channels": in_channels,
        "out_channels": out_channels,
        "batch_size": batch_size,
        "spatial_shape": list(spatial_shape),
        "dropout_p": dropout_p,
        "use_cin": use_cin,
        "amp_requested": amp,
        "trainable_params": num_params,
        "static_memory_estimate": static_est,
    }

    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        total_vram_mib = props.total_memory / (1024.0 ** 2)
        report["gpu_name"] = props.name
        report["total_vram_mib"] = round(total_vram_mib, 2)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        stage = "allocation"
        try:
            x = torch.randn((batch_size, in_channels, *spatial_shape), device=device, dtype=torch.float32)
            target = torch.randint(0, 2, (batch_size, out_channels, *spatial_shape), device=device).float()
            cond = (
                torch.randn((batch_size, effective_cond_dim), device=device, dtype=torch.float32)
                if use_cin
                else None
            )

            stage = "forward"
            t0 = time.perf_counter()
            with torch.amp.autocast(device_type="cuda", enabled=amp):
                logits = model(x, cond=cond)
                loss = criterion(logits, target)
            torch.cuda.synchronize(device)
            t1 = time.perf_counter()

            stage = "backward"
            loss.backward()
            torch.cuda.synchronize(device)
            t2 = time.perf_counter()

            stage = "optimizer_step"
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize(device)
            t3 = time.perf_counter()

            peak_alloc = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
            peak_res = torch.cuda.max_memory_reserved(device) / (1024.0 ** 2)
            report.update(
                {
                    "status": "ok",
                    "output_shape": list(logits.shape),
                    "loss_value": float(loss.detach().item()),
                    "forward_sec": round(t1 - t0, 4),
                    "backward_sec": round(t2 - t1, 4),
                    "step_sec": round(t3 - t2, 4),
                    "peak_allocated_mib": round(peak_alloc, 2),
                    "peak_reserved_mib": round(peak_res, 2),
                    "vram_utilization_pct": round(100.0 * peak_res / total_vram_mib, 2),
                }
            )
            if peak_res / total_vram_mib > 0.85:
                report["warning"] = (
                    "Peak reserved VRAM exceeds 85% of total GPU memory. "
                    "Consider --amp, smaller crop size, or gradient checkpointing."
                )
        except torch.cuda.OutOfMemoryError as exc:
            torch.cuda.empty_cache()
            report.update(
                {
                    "status": "oom",
                    "oom_stage": stage,
                    "error": str(exc),
                    "mitigation": (
                        "Retry with --amp, reduce --batch-size to 1, crop to a smaller "
                        "multiple of 32 (e.g., 96x96x96), or add gradient checkpointing."
                    ),
                }
            )
    else:
        report["fallback_note"] = (
            "CUDA is unavailable; measured CPU process RSS delta and timing only. "
            "Run this script on a CUDA GPU for actual VRAM measurements."
        )
        x = torch.randn((batch_size, in_channels, *spatial_shape), device=device, dtype=torch.float32)
        target = torch.randint(0, 2, (batch_size, out_channels, *spatial_shape), device=device).float()
        cond = (
            torch.randn((batch_size, effective_cond_dim), device=device, dtype=torch.float32)
            if use_cin
            else None
        )
        t0 = time.perf_counter()
        logits = model(x, cond=cond)
        loss = criterion(logits, target)
        t1 = time.perf_counter()
        loss.backward()
        t2 = time.perf_counter()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        t3 = time.perf_counter()
        rss_after_mib = proc.memory_info().rss / (1024.0 ** 2)
        report.update(
            {
                "status": "ok_cpu_fallback",
                "output_shape": list(logits.shape),
                "loss_value": float(loss.detach().item()),
                "forward_sec": round(t1 - t0, 4),
                "backward_sec": round(t2 - t1, 4),
                "step_sec": round(t3 - t2, 4),
                "rss_before_mib": round(rss_before_mib, 2),
                "rss_after_mib": round(rss_after_mib, 2),
                "rss_delta_mib": round(rss_after_mib - rss_before_mib, 2),
            }
        )

    return report


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Profile single-case ResUNet3D memory usage.")
    parser.add_argument("--in-channels", type=int, default=5, choices=[1, 4, 5])
    parser.add_argument("--out-channels", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--shape", type=int, nargs=3, default=[128, 128, 128], metavar=("D", "H", "W"))
    parser.add_argument("--dropout-p", type=float, default=0.2)
    parser.add_argument("--use-cin", action="store_true")
    parser.add_argument("--cond-dim", type=int, default=0)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--output-json", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    report = profile_single_case(
        in_channels=args.in_channels,
        out_channels=args.out_channels,
        batch_size=args.batch_size,
        spatial_shape=(int(args.shape[0]), int(args.shape[1]), int(args.shape[2])),
        dropout_p=args.dropout_p,
        use_cin=args.use_cin,
        cond_dim=args.cond_dim,
        amp=args.amp,
        device_pref=args.device,
    )
    rendered = json.dumps(report, indent=2, sort_keys=True)
    print(rendered)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(rendered + "\n", encoding="utf-8")
    return 1 if report.get("status") == "oom" else 0


if __name__ == "__main__":
    raise SystemExit(main())
