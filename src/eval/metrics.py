"""Segmentation evaluation metrics: Dice, IoU, anisotropic HD95 (mm), and volume stats."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from numpy.typing import ArrayLike
from scipy import ndimage

from src.contracts.case_data import validate_affine


def _validate_binary_pair(
    pred_mask: ArrayLike,
    gt_mask: ArrayLike,
) -> tuple[np.ndarray, np.ndarray]:
    pred = np.asarray(pred_mask)
    gt = np.asarray(gt_mask)
    if pred.ndim != 3 or gt.ndim != 3:
        raise ValueError(
            f"Expected 3D masks, got pred={pred.shape}, gt={gt.shape}"
        )
    if pred.shape != gt.shape:
        raise ValueError(
            f"Mask shape mismatch: pred={pred.shape}, gt={gt.shape}"
        )
    if not np.all(np.isfinite(pred)) or not np.all(np.isfinite(gt)):
        raise ValueError("Masks contain non-finite values (NaN/Inf)")
    return (pred > 0), (gt > 0)


def compute_dice(pred_mask: ArrayLike, gt_mask: ArrayLike) -> float:
    """Compute binary Whole-Tumour Dice coefficient in ``[0, 1]``.

    Convention: returns ``1.0`` when both masks are empty, ``0.0`` when exactly one is empty.
    """
    pred_b, gt_b = _validate_binary_pair(pred_mask, gt_mask)
    pred_sum = int(np.count_nonzero(pred_b))
    gt_sum = int(np.count_nonzero(gt_b))
    if pred_sum == 0 and gt_sum == 0:
        return 1.0
    if pred_sum == 0 or gt_sum == 0:
        return 0.0
    inter = int(np.count_nonzero(pred_b & gt_b))
    return float((2.0 * inter) / (pred_sum + gt_sum))


def compute_iou(pred_mask: ArrayLike, gt_mask: ArrayLike) -> float:
    """Compute binary Intersection-over-Union (Jaccard index) in ``[0, 1]``."""
    pred_b, gt_b = _validate_binary_pair(pred_mask, gt_mask)
    pred_sum = int(np.count_nonzero(pred_b))
    gt_sum = int(np.count_nonzero(gt_b))
    if pred_sum == 0 and gt_sum == 0:
        return 1.0
    if pred_sum == 0 or gt_sum == 0:
        return 0.0
    inter = int(np.count_nonzero(pred_b & gt_b))
    union = pred_sum + gt_sum - inter
    return float(inter / union)


def _extract_surface_mask(binary_mask: np.ndarray) -> np.ndarray:
    """Extract 6-connected 1-voxel-thick surface boundary voxels."""
    structure = ndimage.generate_binary_structure(rank=3, connectivity=1)
    eroded = ndimage.binary_erosion(binary_mask, structure=structure, border_value=0)
    return binary_mask & (~eroded)


def compute_hd95_mm(
    pred_mask: ArrayLike,
    gt_mask: ArrayLike,
    voxel_spacing: Sequence[float],
) -> float:
    """Compute symmetric 95th-percentile surface Hausdorff Distance in millimeters.

    Convention:
    - Returns ``0.0`` if both masks are empty.
    - Returns ``float('inf')`` if exactly one mask is empty (never fabricated).
    """
    pred_b, gt_b = _validate_binary_pair(pred_mask, gt_mask)
    if len(voxel_spacing) != 3:
        raise ValueError(f"voxel_spacing must have length 3, got {voxel_spacing!r}")
    spacing = tuple(float(s) for s in voxel_spacing)
    if any(not np.isfinite(s) or s <= 0.0 for s in spacing):
        raise ValueError(f"voxel_spacing values must be finite and > 0, got {spacing!r}")

    pred_empty = int(np.count_nonzero(pred_b)) == 0
    gt_empty = int(np.count_nonzero(gt_b)) == 0
    if pred_empty and gt_empty:
        return 0.0
    if pred_empty or gt_empty:
        return float("inf")

    pred_surf = _extract_surface_mask(pred_b)
    gt_surf = _extract_surface_mask(gt_b)

    # Exact Euclidean distance (in mm) from every voxel to the nearest surface voxel.
    dist_to_gt = ndimage.distance_transform_edt(~gt_surf, sampling=spacing)
    dist_to_pred = ndimage.distance_transform_edt(~pred_surf, sampling=spacing)

    d_pred_to_gt = dist_to_gt[pred_surf]
    d_gt_to_pred = dist_to_pred[gt_surf]
    all_distances = np.concatenate([d_pred_to_gt, d_gt_to_pred])
    return float(np.percentile(all_distances, 95))


def compute_segmentation_metrics(
    pred_mask: ArrayLike,
    gt_mask: ArrayLike,
    *,
    voxel_spacing: Sequence[float],
    affine: ArrayLike | None = None,
) -> dict[str, float | int]:
    """Compute Dice, IoU, HD95 (mm), and exact physical voxel volumes."""
    pred_b, gt_b = _validate_binary_pair(pred_mask, gt_mask)
    if affine is not None:
        aff = validate_affine(affine, "affine")
        voxel_vol_mm3 = abs(float(np.linalg.det(aff[:3, :3])))
    else:
        voxel_vol_mm3 = float(np.prod([float(s) for s in voxel_spacing]))

    pred_voxels = int(np.count_nonzero(pred_b))
    gt_voxels = int(np.count_nonzero(gt_b))
    pred_vol = pred_voxels * voxel_vol_mm3
    gt_vol = gt_voxels * voxel_vol_mm3

    return {
        "dice": compute_dice(pred_b, gt_b),
        "iou": compute_iou(pred_b, gt_b),
        "hd95_mm": compute_hd95_mm(pred_b, gt_b, voxel_spacing),
        "pred_voxels": pred_voxels,
        "gt_voxels": gt_voxels,
        "pred_volume_mm3": float(pred_vol),
        "gt_volume_mm3": float(gt_vol),
        "volume_diff_mm3": float(pred_vol - gt_vol),
    }
