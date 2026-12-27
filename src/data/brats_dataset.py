"""BraTS 2020 manifest-governed PyTorch Dataset and deterministic preprocessing.

Reads strictly from ``artifacts/week8/locked_split_manifest.json`` after verifying
its SHA-256 integrity, honors documented filename aliases (e.g.,
``BraTS20_Training_355 -> W39_1998.09.19_Segm.nii``), and keeps ``data/raw/``
strictly read-only.

Channel order (Branch C — fixed): ``("t1", "t1ce", "t2", "flair")``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal, Mapping, Sequence

import nibabel as nib
import numpy as np
from torch.utils.data import Dataset
import torch

from src.contracts.case_data import (
    BranchEligibility,
    CaseData,
    ModalityPaths,
    ReportMetadata,
    Shape3D,
    SplitName,
    crop_volume,
    spacing_from_affine,
    validate_affine,
)
from src.data.audit_splits import verify_manifest_integrity

BRANCH_C_CHANNEL_ORDER: tuple[str, ...] = ("t1", "t1ce", "t2", "flair")
CANONICAL_BRATS_LABELS: frozenset[int] = frozenset({0, 1, 2, 4})
TargetRegion = Literal["wt", "tc", "et", "wt_tc_et"]
CropMode = Literal["center_fg", "center_volume", "train_tumor_centered"]

DEFAULT_MANIFEST_PATH = Path("artifacts/week8/locked_split_manifest.json")


def map_brats_labels(
    seg: np.ndarray,
    target: TargetRegion = "wt",
) -> np.ndarray:
    """Map BraTS segmentation labels ``{0, 1, 2, 4}`` to binary or multi-region targets.

    - ``"wt"`` (Whole Tumor): ``(seg > 0)`` -> shape ``(1, D, H, W)`` float32
    - ``"tc"`` (Tumor Core): ``seg in {1, 4}`` -> shape ``(1, D, H, W)`` float32
    - ``"et"`` (Enhancing Tumor): ``seg == 4`` -> shape ``(1, D, H, W)`` float32
    - ``"wt_tc_et"``: stacked ``[WT, TC, ET]`` -> shape ``(3, D, H, W)`` float32
    """
    if not isinstance(seg, np.ndarray) or seg.ndim != 3:
        raise ValueError(f"Expected 3D segmentation array, got shape {getattr(seg, 'shape', None)}")
    if not np.all(np.isfinite(seg)):
        raise ValueError("Segmentation array contains non-finite values")
    seg_int = np.rint(seg).astype(np.int16)
    if not np.allclose(seg, seg_int, atol=1e-5):
        raise ValueError("Segmentation array contains non-integer label values")
    unique_labels = {int(v) for v in np.unique(seg_int)}
    unexpected = unique_labels - CANONICAL_BRATS_LABELS
    if unexpected:
        raise ValueError(
            f"Unexpected BraTS segmentation labels {sorted(unexpected)}; "
            f"expected subset of {sorted(CANONICAL_BRATS_LABELS)}"
        )

    if target == "wt":
        return (seg_int > 0).astype(np.float32)[None, ...]
    if target == "tc":
        return np.isin(seg_int, (1, 4)).astype(np.float32)[None, ...]
    if target == "et":
        return (seg_int == 4).astype(np.float32)[None, ...]
    if target == "wt_tc_et":
        wt = (seg_int > 0).astype(np.float32)
        tc = np.isin(seg_int, (1, 4)).astype(np.float32)
        et = (seg_int == 4).astype(np.float32)
        return np.stack([wt, tc, et], axis=0)
    raise ValueError(f"Unsupported target region: {target!r}")


def zscore_normalize_foreground(
    volume: np.ndarray,
    *,
    foreground_mask: np.ndarray | None = None,
    eps: float = 1e-8,
) -> np.ndarray:
    """Apply deterministic per-volume foreground z-score normalization (background=0)."""
    arr = np.asarray(volume, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D volume, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Input MRI volume contains non-finite values (NaN/Inf)")

    fg = (arr != 0.0) if foreground_mask is None else np.asarray(foreground_mask, dtype=bool)
    if fg.shape != arr.shape:
        raise ValueError(f"foreground_mask shape {fg.shape} != volume shape {arr.shape}")

    out = np.zeros_like(arr, dtype=np.float32)
    if not np.any(fg):
        return out

    vals = arr[fg].astype(np.float64)
    mean = float(np.mean(vals))
    std = float(np.std(vals))
    if std <= eps:
        # Constant foreground volume: zero-center safely without division by zero.
        out[fg] = (vals - mean).astype(np.float32)
    else:
        out[fg] = ((vals - mean) / std).astype(np.float32)

    if not np.all(np.isfinite(out)):
        raise AssertionError("Normalized volume contains non-finite values")
    return out


def compute_foreground_bbox(mask_3d: np.ndarray) -> tuple[Shape3D, Shape3D]:
    """Return ``(min_idx, max_idx_exclusive)`` bounding box of non-zero voxels."""
    coords = np.argwhere(mask_3d)
    if coords.size == 0:
        s = tuple(int(d) for d in mask_3d.shape)
        return (0, 0, 0), (s[0], s[1], s[2])
    mins = coords.min(axis=0)
    maxs = coords.max(axis=0) + 1
    return (int(mins[0]), int(mins[1]), int(mins[2])), (
        int(maxs[0]),
        int(maxs[1]),
        int(maxs[2]),
    )


def _clamp_offset(center: Sequence[float], full_shape: Shape3D, crop_shape: Shape3D) -> Shape3D:
    offsets: list[int] = []
    for axis in range(3):
        if crop_shape[axis] > full_shape[axis]:
            raise ValueError(
                f"crop_shape[{axis}]={crop_shape[axis]} exceeds full_shape[{axis}]={full_shape[axis]}"
            )
        max_start = full_shape[axis] - crop_shape[axis]
        start = int(round(float(center[axis]) - 0.5 * crop_shape[axis]))
        offsets.append(max(0, min(start, max_start)))
    return (offsets[0], offsets[1], offsets[2])


def compute_reproducible_crop_box(
    full_shape: Shape3D,
    crop_shape: Shape3D,
    *,
    mode: CropMode = "center_fg",
    split: SplitName = "val",
    fg_bbox: tuple[Shape3D, Shape3D] | None = None,
    target_mask: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[Shape3D, Shape3D]:
    """Compute a deterministic, leak-free ``(crop_offset, crop_shape)`` pair.

    Zero-leakage guardrail: ``target_mask`` is strictly forbidden when
    ``split != "train"`` or ``mode != "train_tumor_centered"``.
    """
    for axis in range(3):
        if crop_shape[axis] < 64 or crop_shape[axis] % 32 != 0:
            raise ValueError(
                f"crop_shape[{axis}]={crop_shape[axis]} must be >= 64 and divisible by 32 "
                "for ResUNet3D compatibility"
            )
        if crop_shape[axis] > full_shape[axis]:
            raise ValueError(
                f"crop_shape {crop_shape} exceeds full_shape {full_shape} on axis {axis}"
            )

    if mode == "train_tumor_centered":
        if split != "train":
            raise ValueError(
                f"Zero-leakage violation: mode='train_tumor_centered' is forbidden for split={split!r}"
            )
        if target_mask is not None and np.any(target_mask > 0):
            t_min, t_max = compute_foreground_bbox(target_mask > 0)
            center = [0.5 * (t_min[a] + t_max[a]) for a in range(3)]
            if rng is not None:
                jitter = rng.integers(-8, 9, size=3)
                center = [center[a] + float(jitter[a]) for a in range(3)]
            return _clamp_offset(center, full_shape, crop_shape), crop_shape
        # Fall through to foreground center if empty target.
        mode = "center_fg"
    elif target_mask is not None:
        raise ValueError(
            f"Zero-leakage violation: target_mask must not be passed for mode={mode!r}"
        )

    if mode == "center_fg" and fg_bbox is not None:
        f_min, f_max = fg_bbox
        center = [0.5 * (f_min[a] + f_max[a]) for a in range(3)]
        return _clamp_offset(center, full_shape, crop_shape), crop_shape

    if mode in ("center_volume", "center_fg"):
        center = [0.5 * full_shape[a] for a in range(3)]
        return _clamp_offset(center, full_shape, crop_shape), crop_shape

    raise ValueError(f"Unsupported crop mode: {mode!r}")


def load_manifest_entries(
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    *,
    split: SplitName,
    branch: Literal["branch_a", "branch_b", "branch_c"] = "branch_c",
) -> tuple[list[dict[str, object]], str]:
    """Verify manifest SHA-256 and return eligible case entries for ``(split, branch)``."""
    verify_manifest_integrity(manifest_path)
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_sha256 = str(raw["manifest_sha256"])
    cases = raw["payload"]["cases"]

    eligible = [
        entry
        for entry in cases
        if entry["split"] == split and bool(entry["eligibility"][branch])
    ]
    if not eligible:
        raise ValueError(
            f"No eligible cases found in {manifest_path} for split={split!r}, branch={branch!r}"
        )
    return eligible, manifest_sha256


def _load_nifti_float32_and_affine(path: Path) -> tuple[np.ndarray, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"NIfTI file not found: {path}")
    img = nib.load(str(path))
    data = np.asarray(img.get_fdata(dtype=np.float32), dtype=np.float32)
    affine = np.asarray(img.affine, dtype=np.float64)
    if data.ndim != 3:
        raise ValueError(f"Expected 3D NIfTI volume in {path}, got shape {data.shape}")
    return data, affine


def _build_report_metadata(entry_report: Mapping[str, object]) -> ReportMetadata:
    rp = entry_report.get("report_path")
    return ReportMetadata(
        report_path=Path(str(rp)) if rp is not None else None,
        available=bool(entry_report.get("available", False)),
        parseable=bool(entry_report.get("parseable", False)),
        laterality=entry_report.get("laterality"),  # type: ignore[arg-type]
        location_cues=tuple(entry_report.get("location_cues", ())),  # type: ignore[arg-type]
        size_cues=tuple(entry_report.get("size_cues", ())),  # type: ignore[arg-type]
        parse_error=entry_report.get("parse_error"),  # type: ignore[arg-type]
    )


class BraTSManifestDataset(Dataset[dict[str, object]]):
    """Read-only BraTS 2020 Branch C dataset driven by ``locked_split_manifest.json``."""

    def __init__(
        self,
        manifest_path: Path = DEFAULT_MANIFEST_PATH,
        *,
        split: SplitName,
        crop_shape: Shape3D = (128, 128, 128),
        target: TargetRegion = "wt",
        crop_mode: CropMode | None = None,
        seed: int = 42,
        max_cases: int | None = None,
        return_full_seg: bool = False,
        channel_order: tuple[str, ...] = BRANCH_C_CHANNEL_ORDER,
        affine_atol: float = 1e-4,
    ) -> None:
        super().__init__()
        if tuple(channel_order) != BRANCH_C_CHANNEL_ORDER:
            raise ValueError(
                f"Branch C requires fixed channel order {BRANCH_C_CHANNEL_ORDER}, "
                f"got {channel_order}"
            )
        entries, manifest_sha256 = load_manifest_entries(
            manifest_path, split=split, branch="branch_c"
        )
        if max_cases is not None:
            if max_cases < 1:
                raise ValueError(f"max_cases must be >= 1, got {max_cases}")
            entries = entries[:max_cases]

        if crop_mode is None:
            effective_mode: CropMode = "train_tumor_centered" if split == "train" else "center_fg"
        else:
            effective_mode = crop_mode
        if split != "train" and effective_mode == "train_tumor_centered":
            raise ValueError(
                f"Zero-leakage violation: crop_mode='train_tumor_centered' forbidden for split={split!r}"
            )

        self.manifest_path = Path(manifest_path)
        self.manifest_sha256 = manifest_sha256
        self.split: SplitName = split
        self.crop_shape: Shape3D = (int(crop_shape[0]), int(crop_shape[1]), int(crop_shape[2]))
        self.target: TargetRegion = target
        self.crop_mode: CropMode = effective_mode
        self.seed = int(seed)
        self.return_full_seg = bool(return_full_seg)
        self.channel_order = tuple(channel_order)
        self.affine_atol = float(affine_atol)
        self.entries = entries

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, index: int) -> dict[str, object]:
        entry = self.entries[index]
        case_id = str(entry["case_id"])
        mod_paths_raw: Mapping[str, str | None] = entry["modality_paths"]  # type: ignore[assignment]
        alias_used = entry.get("alias_used")

        volumes: list[np.ndarray] = []
        ref_affine: np.ndarray | None = None
        ref_shape: Shape3D | None = None

        for mod in self.channel_order:
            p_str = mod_paths_raw.get(mod)
            if p_str is None:
                raise ValueError(f"Case {case_id!r} missing path for modality {mod!r}")
            vol, aff = _load_nifti_float32_and_affine(Path(p_str))
            aff_valid = validate_affine(aff, f"{case_id}.{mod}.affine")
            if ref_affine is None:
                ref_affine = np.array(aff_valid, dtype=np.float64, copy=True)
                ref_shape = (int(vol.shape[0]), int(vol.shape[1]), int(vol.shape[2]))
            else:
                if tuple(int(d) for d in vol.shape) != ref_shape:
                    raise ValueError(
                        f"Case {case_id!r} modality {mod!r} shape {vol.shape} != {ref_shape}"
                    )
                if not np.allclose(aff_valid, ref_affine, rtol=0.0, atol=self.affine_atol):
                    raise ValueError(
                        f"Case {case_id!r} modality {mod!r} affine mismatch vs {self.channel_order[0]}"
                    )
            volumes.append(vol)

        assert ref_affine is not None and ref_shape is not None

        seg_str = mod_paths_raw.get("seg")
        if seg_str is None:
            raise ValueError(f"Case {case_id!r} missing seg path")
        seg_raw, seg_aff = _load_nifti_float32_and_affine(Path(seg_str))
        if tuple(int(d) for d in seg_raw.shape) != ref_shape:
            raise ValueError(f"Case {case_id!r} seg shape {seg_raw.shape} != {ref_shape}")
        if not np.allclose(seg_aff, ref_affine, rtol=0.0, atol=self.affine_atol):
            raise ValueError(f"Case {case_id!r} seg affine mismatch vs {self.channel_order[0]}")

        full_target = map_brats_labels(seg_raw, target=self.target)  # (C_out, D, H, W)
        fg_union = np.zeros(ref_shape, dtype=bool)
        norm_channels: list[np.ndarray] = []
        for vol in volumes:
            fg_union |= vol != 0.0
            norm_channels.append(zscore_normalize_foreground(vol))
        image_full = np.stack(norm_channels, axis=0).astype(np.float32)  # (4, D, H, W)

        fg_bbox = compute_foreground_bbox(fg_union)
        # Deterministic per-case RNG keyed by (seed, index) so multiprocessing stays reproducible.
        case_rng = (
            np.random.default_rng(self.seed + index * 1009)
            if self.crop_mode == "train_tumor_centered"
            else None
        )
        crop_offset, crop_shape = compute_reproducible_crop_box(
            ref_shape,
            self.crop_shape,
            mode=self.crop_mode,
            split=self.split,
            fg_bbox=fg_bbox,
            target_mask=(full_target[0] if self.crop_mode == "train_tumor_centered" else None),
            rng=case_rng,
        )

        cropped_img = crop_volume(image_full, ref_affine, crop_offset, crop_shape)
        cropped_tgt = crop_volume(full_target, ref_affine, crop_offset, crop_shape)

        elig_raw: Mapping[str, object] = entry["eligibility"]  # type: ignore[assignment]
        eligibility = BranchEligibility(
            branch_a=bool(elig_raw["branch_a"]),
            branch_b=bool(elig_raw["branch_b"]),
            branch_c=bool(elig_raw["branch_c"]),
            exclusion_reasons=tuple(elig_raw.get("exclusion_reasons", ())),  # type: ignore[arg-type]
        )
        modalities = ModalityPaths(
            t1=Path(mod_paths_raw["t1"]) if mod_paths_raw.get("t1") else None,
            t1ce=Path(mod_paths_raw["t1ce"]) if mod_paths_raw.get("t1ce") else None,
            t2=Path(mod_paths_raw["t2"]) if mod_paths_raw.get("t2") else None,
            flair=Path(mod_paths_raw["flair"]) if mod_paths_raw.get("flair") else None,
            seg=Path(mod_paths_raw["seg"]) if mod_paths_raw.get("seg") else None,
        )
        report_meta = _build_report_metadata(entry["report"])  # type: ignore[arg-type]
        case_data = CaseData(
            case_id=case_id,
            split=self.split,
            affine=ref_affine,  # type: ignore[arg-type]
            voxel_spacing=spacing_from_affine(ref_affine),
            modalities=modalities,
            eligibility=eligibility,
            report=report_meta,
            full_shape=ref_shape,
            crop_offset=crop_offset,
            crop_shape=crop_shape,
        )

        sample: dict[str, object] = {
            "image": torch.from_numpy(cropped_img.volume),
            "mask": torch.from_numpy(cropped_tgt.volume),
            "case_data": case_data,
            "crop_affine": cropped_img.affine,
            "alias_used": alias_used,
        }
        if self.return_full_seg:
            sample["full_seg"] = full_target[0].astype(np.uint8)
        return sample


def collate_case_batch(batch: Sequence[dict[str, object]]) -> dict[str, object]:
    """Custom DataLoader collate function preserving immutable ``CaseData`` objects."""
    images = torch.stack([b["image"] for b in batch], dim=0)  # type: ignore[misc]
    masks = torch.stack([b["mask"] for b in batch], dim=0)  # type: ignore[misc]
    out: dict[str, object] = {
        "image": images,
        "mask": masks,
        "case_data": [b["case_data"] for b in batch],
        "crop_affine": [b["crop_affine"] for b in batch],
        "alias_used": [b["alias_used"] for b in batch],
    }
    if "full_seg" in batch[0]:
        out["full_seg"] = [b["full_seg"] for b in batch]
    return out
