"""Phase 3: Branch C evaluation with MC Dropout uncertainty and Worker 3 STL mesh export.

Evaluates a Branch C checkpoint strictly in full original NIfTI volume space via
``pad_mask_for_case()``, computes Dice, IoU, anisotropic HD95 (mm), and epistemic
variance stats, and reconstructs representative predicted masks across all 3
explicit smoothing levels in ``configs/mesh_smoothing.json``.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from src.contracts.case_data import CaseData, pad_mask_for_case
from src.data.brats_dataset import DEFAULT_MANIFEST_PATH, BraTSManifestDataset
from src.eval.metrics import compute_dice, compute_segmentation_metrics
from src.mesh.reconstruct import DEFAULT_MESH_CONFIG_PATH, load_mesh_config, reconstruct_case_meshes
from src.models.unet3d import ResUNet3D
from src.utils.reproducibility import (
    assert_not_under_raw_data,
    get_git_info,
    seed_everything,
    sha256_file,
    write_json,
)

PER_CASE_COLUMNS: tuple[str, ...] = (
    "case_id",
    "split",
    "alias_used",
    "dice",
    "iou",
    "hd95_mm",
    "crop_dice",
    "pred_voxels",
    "gt_voxels",
    "pred_volume_mm3",
    "gt_volume_mm3",
    "volume_diff_mm3",
    "mean_epistemic_variance",
    "max_epistemic_variance",
    "mean_pred_fg_variance",
    "crop_offset",
    "crop_shape",
)


def evaluate_branch_c(
    *,
    checkpoint_path: Path,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    split: str = "val",
    output_dir: Path | None = None,
    mc_samples: int = 5,
    threshold: float = 0.5,
    max_cases: int | None = None,
    n_mesh_cases: int = 3,
    mesh_config_path: Path = DEFAULT_MESH_CONFIG_PATH,
    crop_shape: tuple[int, int, int] | None = None,
    seed: int = 42,
    device_pref: str = "auto",
) -> dict[str, object]:
    """Evaluate a saved Branch C checkpoint and export metrics + 3-level STL summaries."""
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if split not in ("val", "test"):
        raise ValueError(f"Evaluation split must be 'val' or 'test', got {split!r}")

    out_dir = checkpoint_path.parent if output_dir is None else output_dir
    assert_not_under_raw_data(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    seed_everything(seed, deterministic=True)
    if device_pref == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif device_pref == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Requested --device cuda, but CUDA is unavailable")
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    ckpt_manifest_sha = str(ckpt["manifest_sha256"])
    ckpt_crop = tuple(int(d) for d in ckpt.get("crop_shape", (128, 128, 128)))
    effective_crop = ckpt_crop if crop_shape is None else crop_shape

    dataset = BraTSManifestDataset(
        manifest_path,
        split=split,  # type: ignore[arg-type]
        crop_shape=(effective_crop[0], effective_crop[1], effective_crop[2]),
        target="wt",
        crop_mode="center_fg",  # Strict zero-leakage evaluation crop.
        seed=seed,
        max_cases=max_cases,
        return_full_seg=True,
    )
    if dataset.manifest_sha256 != ckpt_manifest_sha:
        raise ValueError(
            f"Manifest SHA-256 mismatch between checkpoint ({ckpt_manifest_sha}) "
            f"and {manifest_path} ({dataset.manifest_sha256})"
        )

    dropout_p = float(ckpt.get("dropout_p", 0.2))
    model = ResUNet3D(
        in_channels=int(ckpt["in_channels"]),
        out_channels=int(ckpt["out_channels"]),
        norm_type=str(ckpt.get("norm_type", "instance")),  # type: ignore[arg-type]
        dropout_p=dropout_p,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    mesh_cfg = load_mesh_config(mesh_config_path)
    meshes_dir = out_dir / "meshes"

    per_case_rows: list[dict[str, object]] = []
    mesh_reports: list[dict[str, object]] = []
    mesh_skipped: list[dict[str, str]] = []
    meshes_exported = 0

    for idx in range(len(dataset)):
        sample = dataset[idx]
        case: CaseData = sample["case_data"]  # type: ignore[assignment]
        image_t: torch.Tensor = sample["image"]  # type: ignore[assignment]
        mask_t: torch.Tensor = sample["mask"]  # type: ignore[assignment]
        crop_affine = sample["crop_affine"]
        full_seg: np.ndarray = sample["full_seg"]  # type: ignore[assignment]
        alias_used = sample["alias_used"]

        x = image_t.unsqueeze(0).to(device)
        if dropout_p > 0.0 and mc_samples >= 2:
            mc_out = model.mc_dropout_predict(
                x, n_samples=mc_samples, activation="sigmoid", seed=seed + idx
            )
            mean_prob = mc_out.mean_prob[0, 0].cpu().numpy()
            var_map = mc_out.variance[0, 0].cpu().numpy()
        else:
            with torch.no_grad():
                logits = model(x)
                mean_prob = torch.sigmoid(logits)[0, 0].cpu().numpy()
            var_map = np.zeros_like(mean_prob, dtype=np.float32)

        pred_crop = (mean_prob >= threshold).astype(np.uint8)
        gt_crop = (mask_t[0].numpy() > 0.5).astype(np.uint8)
        crop_dice = compute_dice(pred_crop, gt_crop)

        # Pad prediction back to exact original NIfTI full volume space before scoring/meshing.
        padded = pad_mask_for_case(
            pred_crop, case, crop_affine=crop_affine, pad_value=0  # type: ignore[arg-type]
        )
        pred_full = padded.mask
        metrics = compute_segmentation_metrics(
            pred_full, full_seg, voxel_spacing=case.voxel_spacing, affine=case.affine_array
        )

        fg_var = float(np.mean(var_map[pred_crop > 0])) if np.any(pred_crop > 0) else 0.0
        row: dict[str, object] = {
            "case_id": case.case_id,
            "split": case.split,
            "alias_used": alias_used or "",
            "dice": round(float(metrics["dice"]), 6),
            "iou": round(float(metrics["iou"]), 6),
            "hd95_mm": float(metrics["hd95_mm"]),
            "crop_dice": round(float(crop_dice), 6),
            "pred_voxels": int(metrics["pred_voxels"]),
            "gt_voxels": int(metrics["gt_voxels"]),
            "pred_volume_mm3": round(float(metrics["pred_volume_mm3"]), 3),
            "gt_volume_mm3": round(float(metrics["gt_volume_mm3"]), 3),
            "volume_diff_mm3": round(float(metrics["volume_diff_mm3"]), 3),
            "mean_epistemic_variance": round(float(np.mean(var_map)), 8),
            "max_epistemic_variance": round(float(np.max(var_map)), 8),
            "mean_pred_fg_variance": round(fg_var, 8),
            "crop_offset": str(list(case.crop_offset)),
            "crop_shape": str(list(case.crop_shape)),
        }
        per_case_rows.append(row)

        if meshes_exported < n_mesh_cases:
            if int(metrics["pred_voxels"]) == 0:
                mesh_skipped.append(
                    {"case_id": case.case_id, "reason": "empty_predicted_mask"}
                )
            else:
                stats_list, summary_path = reconstruct_case_meshes(
                    pred_crop,
                    case,
                    meshes_dir / case.case_id,
                    config=mesh_cfg,
                    mask_is_cropped=True,
                    crop_affine=crop_affine,  # type: ignore[arg-type]
                )
                gt_vol = float(metrics["gt_volume_mm3"])
                level_entries = []
                for st in stats_list:
                    err_vs_gt_pct = (
                        100.0 * (st.mesh_volume_mm3 - gt_vol) / gt_vol if gt_vol > 0.0 else 0.0
                    )
                    level_entries.append(
                        {
                            "smoothing_level": st.smoothing_level,
                            "method": st.method,
                            "iterations": st.iterations,
                            "stl_path": st.stl_path,
                            "stl_sha256": st.stl_sha256,
                            "vertex_count": st.vertex_count,
                            "face_count": st.face_count,
                            "is_watertight": st.is_watertight,
                            "mesh_volume_mm3": round(st.mesh_volume_mm3, 3),
                            "pred_filtered_voxel_volume_mm3": round(
                                st.filtered_voxel_volume_mm3, 3
                            ),
                            "gt_mask_volume_mm3": round(gt_vol, 3),
                            "mesh_vs_gt_volume_error_pct": round(err_vs_gt_pct, 3),
                        }
                    )
                mesh_reports.append(
                    {
                        "case_id": case.case_id,
                        "source": "predicted_mask",
                        "summary_json": summary_path.as_posix(),
                        "levels": level_entries,
                    }
                )
                meshes_exported += 1

    csv_path = out_dir / f"eval_{split}_per_case.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(PER_CASE_COLUMNS))
        writer.writeheader()
        writer.writerows(per_case_rows)

    dices = [float(r["dice"]) for r in per_case_rows]
    ious = [float(r["iou"]) for r in per_case_rows]
    hd95s = [float(r["hd95_mm"]) for r in per_case_rows]
    finite_hd95 = [v for v in hd95s if np.isfinite(v)]

    summary: dict[str, object] = {
        "branch": "branch_c",
        "split": split,
        "evaluated_cases": len(per_case_rows),
        "checkpoint_path": checkpoint_path.as_posix(),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "checkpoint_epoch": int(ckpt.get("epoch", -1)),
        "manifest_path": manifest_path.as_posix(),
        "manifest_sha256": dataset.manifest_sha256,
        "crop_shape": list(effective_crop),
        "threshold": threshold,
        "mc_samples": mc_samples,
        "device": str(device),
        "metrics": {
            "dice_mean": float(np.mean(dices)),
            "dice_std": float(np.std(dices)),
            "dice_median": float(np.median(dices)),
            "iou_mean": float(np.mean(ious)),
            "iou_std": float(np.std(ious)),
            "hd95_finite_count": len(finite_hd95),
            "hd95_inf_count": len(hd95s) - len(finite_hd95),
            "hd95_mean_mm_finite": (float(np.mean(finite_hd95)) if finite_hd95 else None),
            "hd95_median_mm_finite": (float(np.median(finite_hd95)) if finite_hd95 else None),
        },
        "mesh_reconstructions": mesh_reports,
        "mesh_skipped": mesh_skipped,
        "per_case_csv": csv_path.as_posix(),
        "git": get_git_info(),
        "evaluated_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_json(out_dir / f"eval_{split}_summary.json", summary)
    return summary


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a Branch C checkpoint with MC Dropout and 3-level STL export."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--mc-samples", type=int, default=5)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument("--n-mesh-cases", type=int, default=3)
    parser.add_argument("--mesh-config", type=Path, default=DEFAULT_MESH_CONFIG_PATH)
    parser.add_argument("--crop-shape", type=int, nargs=3, default=None, metavar=("D", "H", "W"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    crop = (
        None
        if args.crop_shape is None
        else (int(args.crop_shape[0]), int(args.crop_shape[1]), int(args.crop_shape[2]))
    )
    summary = evaluate_branch_c(
        checkpoint_path=args.checkpoint,
        manifest_path=args.manifest,
        split=args.split,
        output_dir=args.output_dir,
        mc_samples=args.mc_samples,
        threshold=args.threshold,
        max_cases=args.max_cases,
        n_mesh_cases=args.n_mesh_cases,
        mesh_config_path=args.mesh_config,
        crop_shape=crop,
        seed=args.seed,
        device_pref=args.device,
    )
    m = summary["metrics"]
    print(f"Evaluation complete ({summary['split']}, n={summary['evaluated_cases']}): {m}")
    print(
        f"Meshes exported: {len(summary['mesh_reconstructions'])} "  # type: ignore[arg-type]
        f"(skipped={len(summary['mesh_skipped'])})"  # type: ignore[arg-type]
    )
    print(f"Per-case CSV: {summary['per_case_csv']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
