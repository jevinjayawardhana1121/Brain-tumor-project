"""Immutable CaseData contract and coordinate-space crop/pad helpers.

Coordinate-space convention
---------------------------
All 3D volume arrays follow nibabel array axis order ``(i, j, k)``, directly
aligned with columns 0, 1, and 2 of the 4x4 homogeneous NIfTI ``affine`` matrix:

    p_world = affine[:3, :3] @ [i, j, k] + affine[:3, 3]

For 4D arrays, axis 0 is the channel dimension ``(C, i, j, k)`` and spatial
axes are ``(1, 2, 3)``. All spatial tuples (``full_shape``, ``crop_offset``,
``crop_shape``, ``voxel_spacing``) use the same ``(i, j, k)`` order.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal, Mapping, NamedTuple, Sequence, TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

SplitName: TypeAlias = Literal["train", "val", "test"]
LateralityLabel: TypeAlias = Literal["left", "right", "bilateral", "midline"]
Shape3D: TypeAlias = tuple[int, int, int]
Spacing3D: TypeAlias = tuple[float, float, float]
AffineRow: TypeAlias = tuple[float, float, float, float]
Affine4x4: TypeAlias = tuple[AffineRow, AffineRow, AffineRow, AffineRow]

VALID_SPLITS: tuple[SplitName, ...] = ("train", "val", "test")
VALID_LATERALITIES: tuple[LateralityLabel, ...] = (
    "left",
    "right",
    "bilateral",
    "midline",
)
REQUIRED_MRI_INPUT_MODALITIES: tuple[str, ...] = ("t1", "t1ce", "t2", "flair")
ALL_MRI_MODALITIES: tuple[str, ...] = ("t1", "t1ce", "t2", "flair", "seg")

DEFAULT_AFFINE_SPACING_ATOL: float = 1e-3
DEFAULT_AFFINE_ROUNDTRIP_ATOL: float = 1e-6
MIN_AFFINE_DETERMINANT: float = 1e-8


class CroppedVolume(NamedTuple):
    """Result of cropping a 3D or channel-first 4D medical volume."""

    volume: NDArray[np.generic]
    affine: NDArray[np.float64]
    full_shape: Shape3D
    crop_offset: Shape3D
    crop_shape: Shape3D


class PaddedVolume(NamedTuple):
    """Result of padding a cropped mask back into full NIfTI volume space."""

    mask: NDArray[np.generic]
    affine: NDArray[np.float64]


def _validate_int_triple(
    values: Sequence[int],
    name: str,
    *,
    allow_zero: bool,
) -> Shape3D:
    """Validate and normalize a 3-element integer tuple, rejecting booleans."""
    if len(values) != 3:
        raise ValueError(f"{name} must have length 3, got {len(values)}: {values!r}")

    normalized: list[int] = []
    for axis, val in enumerate(values):
        if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
            raise TypeError(
                f"{name}[{axis}] must be an integer (not bool), got {type(val).__name__}: {val!r}"
            )
        ival = int(val)
        if allow_zero:
            if ival < 0:
                raise ValueError(f"{name}[{axis}] must be >= 0, got {ival}")
        else:
            if ival <= 0:
                raise ValueError(f"{name}[{axis}] must be > 0, got {ival}")
        normalized.append(ival)

    return (normalized[0], normalized[1], normalized[2])


def _validate_spacing_triple(values: Sequence[float]) -> Spacing3D:
    """Validate and normalize a strictly positive, finite 3D voxel spacing tuple."""
    if len(values) != 3:
        raise ValueError(f"voxel_spacing must have length 3, got {len(values)}: {values!r}")

    normalized: list[float] = []
    for axis, val in enumerate(values):
        if isinstance(val, bool) or not isinstance(val, (int, float, np.number)):
            raise TypeError(
                f"voxel_spacing[{axis}] must be numeric, got {type(val).__name__}: {val!r}"
            )
        fval = float(val)
        if not np.isfinite(fval) or fval <= 0.0:
            raise ValueError(
                f"voxel_spacing[{axis}] must be finite and > 0, got {fval!r}"
            )
        normalized.append(fval)

    return (normalized[0], normalized[1], normalized[2])


def validate_affine(affine: ArrayLike, name: str = "affine") -> NDArray[np.float64]:
    """Validate a 4x4 homogeneous invertible affine matrix and return a read-only copy."""
    arr = np.asarray(affine, dtype=np.float64)
    if arr.shape != (4, 4):
        raise ValueError(f"{name} must have shape (4, 4), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values (NaN/Inf)")
    expected_last_row = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    if not np.allclose(arr[3, :], expected_last_row, rtol=0.0, atol=1e-6):
        raise ValueError(
            f"{name} last row must be [0, 0, 0, 1], got {arr[3, :].tolist()}"
        )
    det = float(np.linalg.det(arr[:3, :3]))
    if not np.isfinite(det) or abs(det) <= MIN_AFFINE_DETERMINANT:
        raise ValueError(
            f"{name} linear 3x3 submatrix is singular or degenerate (det={det:.3e})"
        )

    out = arr.copy()
    out[3, :] = expected_last_row
    out.setflags(write=False)
    return out


def affine_to_tuple(affine: ArrayLike) -> Affine4x4:
    """Validate and convert a 4x4 affine matrix into an immutable nested tuple."""
    arr = validate_affine(affine)
    return (
        (float(arr[0, 0]), float(arr[0, 1]), float(arr[0, 2]), float(arr[0, 3])),
        (float(arr[1, 0]), float(arr[1, 1]), float(arr[1, 2]), float(arr[1, 3])),
        (float(arr[2, 0]), float(arr[2, 1]), float(arr[2, 2]), float(arr[2, 3])),
        (0.0, 0.0, 0.0, 1.0),
    )


def spacing_from_affine(affine: ArrayLike) -> Spacing3D:
    """Compute voxel spacing (column L2 norms of the 3x3 linear block) from an affine."""
    arr = validate_affine(affine)
    norms = np.linalg.norm(arr[:3, :3], axis=0)
    return _validate_spacing_triple([float(n) for n in norms])


def _normalize_optional_path(value: Path | str | None, name: str) -> Path | None:
    if value is None:
        return None
    if isinstance(value, Path):
        return value
    if isinstance(value, str):
        if not value.strip():
            raise ValueError(f"{name} must not be a blank string")
        return Path(value)
    raise TypeError(f"{name} must be Path, str, or None, got {type(value).__name__}")


def _validate_crop_bounds(
    full_shape: Shape3D | None,
    crop_offset: Shape3D | None,
    crop_shape: Shape3D | None,
) -> None:
    """Enforce pairing and bounds invariants for full/crop spatial geometry."""
    if (crop_offset is None) != (crop_shape is None):
        raise ValueError(
            "crop_offset and crop_shape must either both be provided or both be None; "
            f"got crop_offset={crop_offset!r}, crop_shape={crop_shape!r}"
        )
    if full_shape is not None and crop_offset is not None and crop_shape is not None:
        for axis in range(3):
            end = crop_offset[axis] + crop_shape[axis]
            if end > full_shape[axis]:
                raise ValueError(
                    f"Crop bounds exceed full_shape on axis {axis}: "
                    f"offset ({crop_offset[axis]}) + size ({crop_shape[axis]}) = {end} "
                    f"> full_shape ({full_shape[axis]})"
                )


def _extract_spatial_shape(volume: np.ndarray, name: str) -> tuple[Shape3D, bool]:
    """Validate volume ndim (3D or channel-first 4D) and return (spatial_shape, has_channel)."""
    if not isinstance(volume, np.ndarray):
        raise TypeError(f"{name} must be a numpy.ndarray, got {type(volume).__name__}")
    if volume.ndim == 3:
        return (int(volume.shape[0]), int(volume.shape[1]), int(volume.shape[2])), False
    if volume.ndim == 4:
        return (int(volume.shape[1]), int(volume.shape[2]), int(volume.shape[3])), True
    raise ValueError(
        f"{name} must be 3D (i, j, k) or channel-first 4D (C, i, j, k), "
        f"got shape {volume.shape}"
    )


@dataclass(frozen=True, slots=True)
class ModalityPaths:
    """Immutable container for BraTS MRI modality and segmentation NIfTI paths."""

    t1: Path | None = None
    t1ce: Path | None = None
    t2: Path | None = None
    flair: Path | None = None
    seg: Path | None = None

    def __post_init__(self) -> None:
        for mod in ALL_MRI_MODALITIES:
            raw = getattr(self, mod)
            object.__setattr__(self, mod, _normalize_optional_path(raw, f"modality.{mod}"))

    def as_dict(self) -> dict[str, Path | None]:
        """Return a shallow mapping of modality name to Path (or None)."""
        return {mod: getattr(self, mod) for mod in ALL_MRI_MODALITIES}

    def as_str_dict(self) -> dict[str, str | None]:
        """Return a JSON-serializable mapping of modality name to POSIX string path."""
        return {
            mod: (p.as_posix() if (p := getattr(self, mod)) is not None else None)
            for mod in ALL_MRI_MODALITIES
        }

    def has_all_inputs(self, *, verify_exists: bool = False) -> bool:
        """Check whether all 4 MRI input modalities (t1, t1ce, t2, flair) are present."""
        for mod in REQUIRED_MRI_INPUT_MODALITIES:
            path: Path | None = getattr(self, mod)
            if path is None:
                return False
            if verify_exists and (not path.is_file() or path.stat().st_size <= 0):
                return False
        return True

    def has_seg(self, *, verify_exists: bool = False) -> bool:
        """Check whether ground-truth segmentation mask is present."""
        if self.seg is None:
            return False
        if verify_exists and (not self.seg.is_file() or self.seg.stat().st_size <= 0):
            return False
        return True


@dataclass(frozen=True, slots=True)
class ReportMetadata:
    """Immutable parsed TextBraTS radiology report status and structured cues."""

    report_path: Path | None = None
    available: bool = False
    parseable: bool = False
    laterality: LateralityLabel | None = None
    location_cues: tuple[str, ...] = ()
    size_cues: tuple[str, ...] = ()
    parse_error: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "report_path",
            _normalize_optional_path(self.report_path, "report.report_path"),
        )
        if not isinstance(self.available, bool):
            raise TypeError("report.available must be bool")
        if not isinstance(self.parseable, bool):
            raise TypeError("report.parseable must be bool")
        if self.parseable and not self.available:
            raise ValueError("report.parseable cannot be True when report.available is False")
        if self.parseable and self.parse_error is not None:
            raise ValueError(
                f"report.parse_error must be None when parseable=True, got {self.parse_error!r}"
            )
        if self.laterality is not None and self.laterality not in VALID_LATERALITIES:
            raise ValueError(
                f"report.laterality must be one of {VALID_LATERALITIES} or None, "
                f"got {self.laterality!r}"
            )
        object.__setattr__(self, "location_cues", tuple(str(c) for c in self.location_cues))
        object.__setattr__(self, "size_cues", tuple(str(c) for c in self.size_cues))

    def to_dict(self) -> dict[str, object]:
        """Serialize report metadata to a JSON-compatible dictionary."""
        return {
            "report_path": self.report_path.as_posix() if self.report_path is not None else None,
            "available": self.available,
            "parseable": self.parseable,
            "laterality": self.laterality,
            "location_cues": list(self.location_cues),
            "size_cues": list(self.size_cues),
            "parse_error": self.parse_error,
        }


@dataclass(frozen=True, slots=True)
class BranchEligibility:
    """Per-branch case eligibility flags for the three-branch experiment."""

    branch_a: bool
    branch_b: bool
    branch_c: bool
    exclusion_reasons: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for field_name in ("branch_a", "branch_b", "branch_c"):
            if not isinstance(getattr(self, field_name), bool):
                raise TypeError(f"eligibility.{field_name} must be bool")
        if self.branch_b and not (self.branch_a and self.branch_c):
            raise ValueError(
                "eligibility.branch_b (multimodal) cannot be True unless both "
                "branch_a (text-only) and branch_c (image-only) are True"
            )
        object.__setattr__(
            self, "exclusion_reasons", tuple(str(r) for r in self.exclusion_reasons)
        )

    def to_dict(self) -> dict[str, object]:
        """Serialize branch eligibility to a JSON-compatible dictionary."""
        return {
            "branch_a": self.branch_a,
            "branch_b": self.branch_b,
            "branch_c": self.branch_c,
            "exclusion_reasons": list(self.exclusion_reasons),
        }


def compute_branch_eligibility(
    modality_exists: Mapping[str, bool],
    report: ReportMetadata,
) -> BranchEligibility:
    """Determine per-branch eligibility from MRI file completeness and report status.

    Rules:
    - Ground-truth ``seg`` is required for supervised training/evaluation of all branches.
    - All 4 input MRI modalities (``t1``, ``t1ce``, ``t2``, ``flair``) are required
      for Branches B and C.
    - A present and parseable report is required for Branches A and B, NOT Branch C.
    """
    reasons: list[str] = []

    missing_inputs = [
        mod for mod in REQUIRED_MRI_INPUT_MODALITIES if not bool(modality_exists.get(mod, False))
    ]
    for mod in missing_inputs:
        reasons.append(f"missing_{mod}")
    has_mri_inputs = len(missing_inputs) == 0

    has_seg = bool(modality_exists.get("seg", False))
    if not has_seg:
        reasons.append("missing_seg")

    has_valid_report = report.available and report.parseable
    if not report.available:
        reasons.append("missing_report")
    elif not report.parseable:
        detail = report.parse_error or "unspecified"
        reasons.append(f"unparseable_report:{detail}")

    branch_c = has_mri_inputs and has_seg
    branch_a = has_valid_report and has_seg
    branch_b = branch_a and branch_c

    return BranchEligibility(
        branch_a=branch_a,
        branch_b=branch_b,
        branch_c=branch_c,
        exclusion_reasons=tuple(reasons),
    )


@dataclass(frozen=True, slots=True)
class CaseData:
    """Immutable contract governing every BraTS 2020 + TextBraTS case across all workers.

    ``affine`` is stored as an immutable 4x4 nested tuple of floats so ``CaseData``
    is strictly immutable, hashable, and safe for equality comparison. Access
    ``affine_array`` or ``crop_affine_array`` for read-only ``np.float64`` arrays.
    """

    case_id: str
    split: SplitName
    affine: Affine4x4
    voxel_spacing: Spacing3D
    modalities: ModalityPaths
    eligibility: BranchEligibility
    report: ReportMetadata = ReportMetadata()
    full_shape: Shape3D | None = None
    crop_offset: Shape3D | None = None
    crop_shape: Shape3D | None = None
    affine_spacing_atol: float = DEFAULT_AFFINE_SPACING_ATOL

    def __post_init__(self) -> None:
        if not isinstance(self.case_id, str) or not self.case_id.strip():
            raise ValueError(f"case_id must be a non-empty string, got {self.case_id!r}")
        if self.case_id != self.case_id.strip():
            raise ValueError(f"case_id must not have leading/trailing whitespace: {self.case_id!r}")
        if any(sep in self.case_id for sep in ("/", "\\")):
            raise ValueError(f"case_id must not contain path separators: {self.case_id!r}")

        if self.split not in VALID_SPLITS:
            raise ValueError(f"split must be one of {VALID_SPLITS}, got {self.split!r}")

        affine_tuple = affine_to_tuple(self.affine)
        object.__setattr__(self, "affine", affine_tuple)

        spacing = _validate_spacing_triple(self.voxel_spacing)
        object.__setattr__(self, "voxel_spacing", spacing)

        derived_spacing = spacing_from_affine(affine_tuple)
        if not np.allclose(spacing, derived_spacing, rtol=0.0, atol=self.affine_spacing_atol):
            raise ValueError(
                f"voxel_spacing {spacing} does not match affine column norms "
                f"{derived_spacing} within atol={self.affine_spacing_atol}"
            )

        if not isinstance(self.modalities, ModalityPaths):
            raise TypeError(
                f"modalities must be ModalityPaths, got {type(self.modalities).__name__}"
            )
        if not isinstance(self.report, ReportMetadata):
            raise TypeError(f"report must be ReportMetadata, got {type(self.report).__name__}")
        if not isinstance(self.eligibility, BranchEligibility):
            raise TypeError(
                f"eligibility must be BranchEligibility, got {type(self.eligibility).__name__}"
            )

        # Enforce report eligibility invariant inside the contract itself.
        if (self.eligibility.branch_a or self.eligibility.branch_b) and not (
            self.report.available and self.report.parseable
        ):
            raise ValueError(
                f"Case {self.case_id!r} cannot be eligible for branch_a or branch_b "
                "without an available and parseable radiology report"
            )

        norm_full = (
            _validate_int_triple(self.full_shape, "full_shape", allow_zero=False)
            if self.full_shape is not None
            else None
        )
        norm_offset = (
            _validate_int_triple(self.crop_offset, "crop_offset", allow_zero=True)
            if self.crop_offset is not None
            else None
        )
        norm_crop = (
            _validate_int_triple(self.crop_shape, "crop_shape", allow_zero=False)
            if self.crop_shape is not None
            else None
        )
        _validate_crop_bounds(norm_full, norm_offset, norm_crop)

        object.__setattr__(self, "full_shape", norm_full)
        object.__setattr__(self, "crop_offset", norm_offset)
        object.__setattr__(self, "crop_shape", norm_crop)

    @property
    def affine_array(self) -> NDArray[np.float64]:
        """Return a read-only (4, 4) float64 numpy view/copy of the full-volume affine."""
        arr = np.array(self.affine, dtype=np.float64, copy=True)
        arr.setflags(write=False)
        return arr

    @property
    def crop_affine_array(self) -> NDArray[np.float64]:
        """Return the read-only (4, 4) float64 affine for the cropped sub-volume."""
        if self.crop_offset is None:
            raise ValueError(f"Case {self.case_id!r} has no crop_offset set")
        return compute_cropped_affine(self.affine_array, self.crop_offset)

    def with_crop(
        self,
        *,
        full_shape: Shape3D,
        crop_offset: Shape3D,
        crop_shape: Shape3D,
    ) -> CaseData:
        """Return a new validated CaseData with updated crop geometry."""
        return replace(
            self,
            full_shape=full_shape,
            crop_offset=crop_offset,
            crop_shape=crop_shape,
        )

    def to_dict(self) -> dict[str, object]:
        """Serialize this CaseData contract to a deterministic JSON-compatible dict."""
        return {
            "case_id": self.case_id,
            "split": self.split,
            "affine": [list(row) for row in self.affine],
            "voxel_spacing": list(self.voxel_spacing),
            "full_shape": list(self.full_shape) if self.full_shape is not None else None,
            "crop_offset": list(self.crop_offset) if self.crop_offset is not None else None,
            "crop_shape": list(self.crop_shape) if self.crop_shape is not None else None,
            "modalities": self.modalities.as_str_dict(),
            "report": self.report.to_dict(),
            "eligibility": self.eligibility.to_dict(),
        }


def compute_cropped_affine(
    full_affine: ArrayLike,
    crop_offset: Sequence[int],
) -> NDArray[np.float64]:
    """Shift a full-volume 4x4 affine origin by ``crop_offset`` in voxel index space.

    Satisfies: ``full_affine @ [x_crop + offset, 1] == crop_affine @ [x_crop, 1]``.
    """
    aff = validate_affine(full_affine, "full_affine")
    offset = _validate_int_triple(crop_offset, "crop_offset", allow_zero=True)
    offset_vec = np.array(offset, dtype=np.float64)

    out = aff.copy()
    out[:3, 3] = aff[:3, :3] @ offset_vec + aff[:3, 3]
    out.setflags(write=False)
    return out


def compute_full_affine(
    crop_affine: ArrayLike,
    crop_offset: Sequence[int],
) -> NDArray[np.float64]:
    """Recover the full-volume 4x4 affine from a cropped affine and ``crop_offset``."""
    aff = validate_affine(crop_affine, "crop_affine")
    offset = _validate_int_triple(crop_offset, "crop_offset", allow_zero=True)
    offset_vec = np.array(offset, dtype=np.float64)

    out = aff.copy()
    out[:3, 3] = aff[:3, 3] - aff[:3, :3] @ offset_vec
    out.setflags(write=False)
    return out


def crop_volume(
    volume: np.ndarray,
    affine: ArrayLike,
    crop_offset: Sequence[int],
    crop_shape: Sequence[int],
) -> CroppedVolume:
    """Crop a 3D ``(i, j, k)`` or 4D ``(C, i, j, k)`` volume and update its 4x4 affine.

    Returns a copied cropped array and exact shifted read-only affine with full
    shape/bounds assertions.
    """
    full_shape, has_channel = _extract_spatial_shape(volume, "volume")
    aff = validate_affine(affine, "affine")
    offset = _validate_int_triple(crop_offset, "crop_offset", allow_zero=True)
    size = _validate_int_triple(crop_shape, "crop_shape", allow_zero=False)
    _validate_crop_bounds(full_shape, offset, size)

    i0, j0, k0 = offset
    di, dj, dk = size
    if has_channel:
        cropped = volume[:, i0 : i0 + di, j0 : j0 + dj, k0 : k0 + dk].copy()
    else:
        cropped = volume[i0 : i0 + di, j0 : j0 + dj, k0 : k0 + dk].copy()

    cropped_affine = compute_cropped_affine(aff, offset)

    return CroppedVolume(
        volume=cropped,
        affine=cropped_affine,
        full_shape=full_shape,
        crop_offset=offset,
        crop_shape=size,
    )


def pad_mask_to_full_space(
    mask: np.ndarray,
    crop_offset: Sequence[int],
    full_shape: Sequence[int],
    crop_affine: ArrayLike,
    *,
    expected_full_affine: ArrayLike | None = None,
    pad_value: int | float | bool = 0,
    affine_atol: float = DEFAULT_AFFINE_ROUNDTRIP_ATOL,
) -> PaddedVolume:
    """Pad a cropped 3D/4D mask back to ``full_shape`` and restore its exact 4x4 affine.

    If ``expected_full_affine`` is supplied, raises ``ValueError`` if the restored
    affine deviates beyond ``affine_atol``.
    """
    crop_shape, has_channel = _extract_spatial_shape(mask, "mask")
    offset = _validate_int_triple(crop_offset, "crop_offset", allow_zero=True)
    target_shape = _validate_int_triple(full_shape, "full_shape", allow_zero=False)
    _validate_crop_bounds(target_shape, offset, crop_shape)

    full_affine = compute_full_affine(crop_affine, offset)
    if expected_full_affine is not None:
        expected = validate_affine(expected_full_affine, "expected_full_affine")
        if not np.allclose(full_affine, expected, rtol=0.0, atol=affine_atol):
            max_err = float(np.max(np.abs(full_affine - expected)))
            raise ValueError(
                f"Restored full affine does not match expected_full_affine "
                f"(max abs error={max_err:.3e} > atol={affine_atol:.3e})"
            )

    i0, j0, k0 = offset
    di, dj, dk = crop_shape

    if has_channel:
        out_shape: tuple[int, ...] = (int(mask.shape[0]), *target_shape)
        padded = np.full(out_shape, pad_value, dtype=mask.dtype)
        padded[:, i0 : i0 + di, j0 : j0 + dj, k0 : k0 + dk] = mask
    else:
        padded = np.full(target_shape, pad_value, dtype=mask.dtype)
        padded[i0 : i0 + di, j0 : j0 + dj, k0 : k0 + dk] = mask

    return PaddedVolume(mask=padded, affine=full_affine)


def crop_volume_for_case(volume: np.ndarray, case: CaseData) -> CroppedVolume:
    """Crop a volume using the geometry locked inside a ``CaseData`` contract."""
    if case.full_shape is None or case.crop_offset is None or case.crop_shape is None:
        raise ValueError(
            f"Case {case.case_id!r} must have full_shape, crop_offset, and crop_shape populated"
        )
    spatial_shape, _ = _extract_spatial_shape(volume, "volume")
    if spatial_shape != case.full_shape:
        raise ValueError(
            f"Case {case.case_id!r} volume spatial shape {spatial_shape} "
            f"does not match CaseData.full_shape {case.full_shape}"
        )
    return crop_volume(
        volume=volume,
        affine=case.affine_array,
        crop_offset=case.crop_offset,
        crop_shape=case.crop_shape,
    )


def pad_mask_for_case(
    mask: np.ndarray,
    case: CaseData,
    *,
    crop_affine: ArrayLike | None = None,
    pad_value: int | float | bool = 0,
    affine_atol: float = DEFAULT_AFFINE_ROUNDTRIP_ATOL,
) -> PaddedVolume:
    """Pad a cropped prediction mask back into full volume space using ``CaseData``."""
    if case.full_shape is None or case.crop_offset is None or case.crop_shape is None:
        raise ValueError(
            f"Case {case.case_id!r} must have full_shape, crop_offset, and crop_shape populated"
        )
    spatial_shape, _ = _extract_spatial_shape(mask, "mask")
    if spatial_shape != case.crop_shape:
        raise ValueError(
            f"Case {case.case_id!r} mask spatial shape {spatial_shape} "
            f"does not match CaseData.crop_shape {case.crop_shape}"
        )

    effective_crop_affine = (
        case.crop_affine_array if crop_affine is None else validate_affine(crop_affine, "crop_affine")
    )
    if crop_affine is not None:
        expected_crop = case.crop_affine_array
        if not np.allclose(effective_crop_affine, expected_crop, rtol=0.0, atol=affine_atol):
            max_err = float(np.max(np.abs(effective_crop_affine - expected_crop)))
            raise ValueError(
                f"Case {case.case_id!r} crop_affine mismatch "
                f"(max abs error={max_err:.3e} > atol={affine_atol:.3e})"
            )

    return pad_mask_to_full_space(
        mask=mask,
        crop_offset=case.crop_offset,
        full_shape=case.full_shape,
        crop_affine=effective_crop_affine,
        expected_full_affine=case.affine_array,
        pad_value=pad_value,
        affine_atol=affine_atol,
    )
