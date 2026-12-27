"""Phase 1 unit tests for CaseData contract, crop/pad round-trips, and split auditing.

Uses synthetic 3D/4D numpy arrays and temporary mock directories only; never
touches ``data/raw/``.
"""

from __future__ import annotations

import csv
import json
from dataclasses import FrozenInstanceError
from pathlib import Path

import numpy as np
import pytest

from src.contracts.case_data import (
    ALL_MRI_MODALITIES,
    BranchEligibility,
    CaseData,
    ModalityPaths,
    ReportMetadata,
    compute_branch_eligibility,
    crop_volume,
    crop_volume_for_case,
    pad_mask_for_case,
    pad_mask_to_full_space,
    spacing_from_affine,
)
from src.data.audit_splits import (
    AUDIT_CSV_COLUMNS,
    AUDIT_CSV_FILENAME,
    MANIFEST_FILENAME,
    DataLeakageError,
    audit_case,
    load_split_ids,
    main as audit_main,
    parse_radiology_report,
    run_audit,
    validate_zero_leakage,
    verify_manifest_integrity,
)


def _make_oblique_affine() -> np.ndarray:
    """Create a deterministic rotated, anisotropic, translated 4x4 affine matrix."""
    theta = np.deg2rad(23.5)
    phi = np.deg2rad(-14.0)
    rz = np.array(
        [
            [np.cos(theta), -np.sin(theta), 0.0],
            [np.sin(theta), np.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    ry = np.array(
        [
            [np.cos(phi), 0.0, np.sin(phi)],
            [0.0, 1.0, 0.0],
            [-np.sin(phi), 0.0, np.cos(phi)],
        ],
        dtype=np.float64,
    )
    spacing = np.diag([0.9, 1.1, 2.0])
    affine = np.eye(4, dtype=np.float64)
    affine[:3, :3] = rz @ ry @ spacing
    affine[:3, 3] = np.array([-118.4, -126.7, -71.2], dtype=np.float64)
    return affine


def _make_mock_splits(n_train: int = 220, n_val: int = 55, n_test: int = 94) -> dict[str, list[str]]:
    total = n_train + n_val + n_test
    ids = [f"BraTS20_Training_{i:03d}" for i in range(1, total + 1)]
    return {
        "train": ids[:n_train],
        "val": ids[n_train : n_train + n_val],
        "test": ids[n_train + n_val :],
    }


def _populate_mock_mri_case(
    brats_dir: Path,
    case_id: str,
    *,
    modalities: tuple[str, ...] = ALL_MRI_MODALITIES,
    ext: str = ".nii.gz",
    content: bytes = b"mock-nifti-bytes",
) -> Path:
    case_dir = brats_dir / case_id
    case_dir.mkdir(parents=True, exist_ok=True)
    for mod in modalities:
        (case_dir / f"{case_id}_{mod}{ext}").write_bytes(content)
    return case_dir


def _make_sample_case(
    *,
    affine: np.ndarray | None = None,
    full_shape: tuple[int, int, int] = (32, 36, 28),
    crop_offset: tuple[int, int, int] | None = (5, 7, 4),
    crop_shape: tuple[int, int, int] | None = (16, 18, 14),
    report: ReportMetadata | None = None,
    eligibility: BranchEligibility | None = None,
) -> CaseData:
    aff = _make_oblique_affine() if affine is None else affine
    spacing = spacing_from_affine(aff)
    rep = (
        ReportMetadata(
            report_path=Path("data/raw/text/BraTS20_Training_001.txt"),
            available=True,
            parseable=True,
            laterality="left",
            location_cues=("frontal",),
            size_cues=("large",),
        )
        if report is None
        else report
    )
    elig = (
        BranchEligibility(branch_a=True, branch_b=True, branch_c=True)
        if eligibility is None
        else eligibility
    )
    modalities = ModalityPaths(
        t1=Path("data/raw/brats/BraTS20_Training_001/BraTS20_Training_001_t1.nii.gz"),
        t1ce=Path("data/raw/brats/BraTS20_Training_001/BraTS20_Training_001_t1ce.nii.gz"),
        t2=Path("data/raw/brats/BraTS20_Training_001/BraTS20_Training_001_t2.nii.gz"),
        flair=Path("data/raw/brats/BraTS20_Training_001/BraTS20_Training_001_flair.nii.gz"),
        seg=Path("data/raw/brats/BraTS20_Training_001/BraTS20_Training_001_seg.nii.gz"),
    )
    return CaseData(
        case_id="BraTS20_Training_001",
        split="train",
        affine=aff,  # type: ignore[arg-type]
        voxel_spacing=spacing,
        modalities=modalities,
        eligibility=elig,
        report=rep,
        full_shape=full_shape,
        crop_offset=crop_offset,
        crop_shape=crop_shape,
    )


# ---------------------------------------------------------------------------
# 1. Zero-leakage and split-count verification
# ---------------------------------------------------------------------------


def test_zero_leakage_accepts_fixed_220_55_94_split() -> None:
    splits = _make_mock_splits()
    validated = validate_zero_leakage(splits)
    assert len(validated["train"]) == 220
    assert len(validated["val"]) == 55
    assert len(validated["test"]) == 94
    assert set(validated["train"]).isdisjoint(validated["val"])
    assert set(validated["train"]).isdisjoint(validated["test"])
    assert set(validated["val"]).isdisjoint(validated["test"])


@pytest.mark.parametrize(
    ("src_split", "dst_split"),
    [
        ("train", "val"),
        ("train", "test"),
        ("val", "test"),
    ],
)
def test_zero_leakage_catches_cross_split_overlap(src_split: str, dst_split: str) -> None:
    splits = _make_mock_splits()
    leaked_id = splits[src_split][0]
    splits[dst_split][0] = leaked_id

    with pytest.raises(DataLeakageError, match=leaked_id):
        validate_zero_leakage(splits)


def test_zero_leakage_catches_intra_split_duplicate_from_file(tmp_path: Path) -> None:
    splits = _make_mock_splits()
    dup_id = splits["train"][0]
    splits["train"][1] = dup_id

    train_file = tmp_path / "train.txt"
    train_file.write_text("# mock train split\n" + "\n".join(splits["train"]) + "\n", encoding="utf-8")
    loaded_train = load_split_ids(train_file)
    assert len(loaded_train) == 220  # Duplicates must NOT be silently deduplicated.

    splits["train"] = loaded_train
    with pytest.raises(DataLeakageError, match=dup_id):
        validate_zero_leakage(splits)


def test_zero_leakage_catches_case_insensitive_collision() -> None:
    splits = _make_mock_splits()
    original = splits["train"][5]
    splits["test"][3] = original.lower()

    with pytest.raises(DataLeakageError, match="Case-insensitive"):
        validate_zero_leakage(splits)


def test_split_count_mismatch_rejected() -> None:
    splits = _make_mock_splits(n_train=219, n_val=55, n_test=94)
    with pytest.raises(ValueError, match="Split count mismatch"):
        validate_zero_leakage(splits)


# ---------------------------------------------------------------------------
# 2. CaseData contract validation and lossless crop/pad round-trip
# ---------------------------------------------------------------------------


def test_case_data_is_immutable_hashable_and_json_serializable() -> None:
    case_a = _make_sample_case()
    case_b = _make_sample_case()
    assert case_a == case_b
    assert hash(case_a) == hash(case_b)

    with pytest.raises(FrozenInstanceError):
        case_a.case_id = "other"  # type: ignore[misc]

    with pytest.raises(ValueError, match="read-only"):
        case_a.affine_array[0, 0] = 99.0

    # with_crop returns a distinct immutable instance without mutating original.
    recropped = case_a.with_crop(
        full_shape=(32, 36, 28),
        crop_offset=(2, 3, 1),
        crop_shape=(10, 12, 8),
    )
    assert recropped.crop_offset == (2, 3, 1)
    assert case_a.crop_offset == (5, 7, 4)

    serialized = json.dumps(case_a.to_dict(), sort_keys=True)
    assert "BraTS20_Training_001" in serialized


def test_case_data_rejects_invalid_geometry_and_illegal_eligibility() -> None:
    good_affine = _make_oblique_affine()
    good_spacing = spacing_from_affine(good_affine)

    # Mismatched voxel spacing vs affine column norms.
    with pytest.raises(ValueError, match="does not match affine"):
        CaseData(
            case_id="c1",
            split="train",
            affine=good_affine,  # type: ignore[arg-type]
            voxel_spacing=(1.0, 1.0, 1.0),
            modalities=ModalityPaths(),
            eligibility=BranchEligibility(branch_a=False, branch_b=False, branch_c=False),
        )

    # Singular affine rejected.
    singular = np.eye(4, dtype=np.float64)
    singular[2, 2] = 0.0
    with pytest.raises(ValueError, match="singular"):
        CaseData(
            case_id="c1",
            split="train",
            affine=singular,  # type: ignore[arg-type]
            voxel_spacing=good_spacing,
            modalities=ModalityPaths(),
            eligibility=BranchEligibility(branch_a=False, branch_b=False, branch_c=False),
        )

    # Boolean rejected for crop_offset.
    with pytest.raises(TypeError, match="not bool"):
        _make_sample_case(crop_offset=(True, 0, 0))  # type: ignore[arg-type]

    # Unpaired crop_offset / crop_shape rejected.
    with pytest.raises(ValueError, match="both be provided"):
        _make_sample_case(crop_offset=(1, 2, 3), crop_shape=None)

    # Out-of-bounds crop rejected.
    with pytest.raises(ValueError, match="exceed full_shape"):
        _make_sample_case(full_shape=(20, 20, 20), crop_offset=(10, 0, 0), crop_shape=(15, 10, 10))

    # Branch B cannot be True when Branch A is False.
    with pytest.raises(ValueError, match="branch_b"):
        BranchEligibility(branch_a=False, branch_b=True, branch_c=True)

    # Branch A/B cannot be True without an available and parseable report.
    missing_report = ReportMetadata(available=False, parseable=False, parse_error="missing")
    with pytest.raises(ValueError, match="without an available and parseable"):
        _make_sample_case(
            report=missing_report,
            eligibility=BranchEligibility(branch_a=True, branch_b=False, branch_c=False),
        )


def test_crop_and_pad_3d_mask_exact_lossless_roundtrip_with_oblique_affine() -> None:
    rng = np.random.default_rng(42)
    full_shape = (30, 34, 26)
    crop_offset = (6, 8, 5)
    crop_shape = (14, 15, 12)
    full_affine = _make_oblique_affine()

    # Build a synthetic BraTS multi-label mask ({0, 1, 2, 4}) strictly inside the crop box.
    full_mask = np.zeros(full_shape, dtype=np.uint8)
    i0, j0, k0 = crop_offset
    di, dj, dk = crop_shape
    labels = rng.choice(np.array([0, 1, 2, 4], dtype=np.uint8), size=crop_shape)
    full_mask[i0 : i0 + di, j0 : j0 + dj, k0 : k0 + dk] = labels
    original_snapshot = full_mask.copy()

    cropped = crop_volume(full_mask, full_affine, crop_offset, crop_shape)
    assert cropped.volume.shape == crop_shape
    assert cropped.volume.dtype == full_mask.dtype
    assert cropped.full_shape == full_shape
    assert cropped.crop_offset == crop_offset
    assert cropped.crop_shape == crop_shape

    # Verify crop returns an independent copy (no mutable aliasing).
    full_mask[i0, j0, k0] = 99
    assert cropped.volume[0, 0, 0] == original_snapshot[i0, j0, k0]
    full_mask[i0, j0, k0] = original_snapshot[i0, j0, k0]

    # Verify voxel-to-world coordinate equivalence at every corner of the crop box.
    for ci in (0, di - 1):
        for cj in (0, dj - 1):
            for ck in (0, dk - 1):
                p_crop = cropped.affine @ np.array([ci, cj, ck, 1.0], dtype=np.float64)
                p_full = full_affine @ np.array(
                    [ci + i0, cj + j0, ck + k0, 1.0], dtype=np.float64
                )
                np.testing.assert_allclose(p_crop, p_full, rtol=0.0, atol=1e-12)

    padded = pad_mask_to_full_space(
        cropped.volume,
        cropped.crop_offset,
        cropped.full_shape,
        cropped.affine,
        expected_full_affine=full_affine,
        pad_value=0,
    )
    assert padded.mask.shape == full_shape
    assert padded.mask.dtype == original_snapshot.dtype
    assert np.array_equal(padded.mask, original_snapshot)
    np.testing.assert_allclose(padded.affine, full_affine, rtol=0.0, atol=1e-12)


def test_crop_and_pad_4d_volume_and_case_helpers_roundtrip() -> None:
    rng = np.random.default_rng(7)
    full_shape = (24, 28, 20)
    crop_offset = (4, 5, 3)
    crop_shape = (12, 13, 10)
    case = _make_sample_case(
        full_shape=full_shape,
        crop_offset=crop_offset,
        crop_shape=crop_shape,
    )

    vol4d = rng.standard_normal((5, *full_shape)).astype(np.float32)
    cropped = crop_volume_for_case(vol4d, case)
    assert cropped.volume.shape == (5, *crop_shape)
    assert cropped.volume.dtype == np.float32
    np.testing.assert_allclose(cropped.affine, case.crop_affine_array, rtol=0.0, atol=1e-12)

    padded = pad_mask_for_case(cropped.volume, case, crop_affine=cropped.affine, pad_value=0.0)
    i0, j0, k0 = crop_offset
    di, dj, dk = crop_shape
    assert padded.mask.shape == (5, *full_shape)
    assert padded.mask.dtype == np.float32
    assert np.array_equal(
        padded.mask[:, i0 : i0 + di, j0 : j0 + dj, k0 : k0 + dk],
        vol4d[:, i0 : i0 + di, j0 : j0 + dj, k0 : k0 + dk],
    )
    # Outside crop box must be strictly pad_value.
    outside_mask = np.ones(padded.mask.shape, dtype=bool)
    outside_mask[:, i0 : i0 + di, j0 : j0 + dj, k0 : k0 + dk] = False
    assert np.all(padded.mask[outside_mask] == 0.0)
    np.testing.assert_allclose(padded.affine, case.affine_array, rtol=0.0, atol=1e-12)

    # Full-volume identity crop boundary case (offset 0, full shape).
    full_case = case.with_crop(
        full_shape=full_shape, crop_offset=(0, 0, 0), crop_shape=full_shape
    )
    id_crop = crop_volume_for_case(vol4d[0], full_case)
    id_pad = pad_mask_for_case(id_crop.volume, full_case)
    assert np.array_equal(id_pad.mask, vol4d[0])
    np.testing.assert_allclose(id_pad.affine, full_case.affine_array, rtol=0.0, atol=1e-12)

    # Corrupted crop_affine must raise ValueError.
    bad_crop_affine = cropped.affine.copy()
    bad_crop_affine[0, 3] += 0.5
    with pytest.raises(ValueError, match="crop_affine mismatch"):
        pad_mask_for_case(cropped.volume, case, crop_affine=bad_crop_affine)


def test_pad_and_crop_reject_invalid_dimensions_and_bounds() -> None:
    affine = _make_oblique_affine()
    with pytest.raises(ValueError, match="must be 3D"):
        crop_volume(np.zeros((10, 10), dtype=np.uint8), affine, (0, 0, 0), (5, 5, 5))

    with pytest.raises(ValueError, match="exceed full_shape"):
        crop_volume(np.zeros((10, 10, 10), dtype=np.uint8), affine, (8, 0, 0), (4, 4, 4))

    with pytest.raises(ValueError, match="expected_full_affine"):
        wrong_full = affine.copy()
        wrong_full[1, 3] += 1.0
        pad_mask_to_full_space(
            np.zeros((4, 4, 4), dtype=np.uint8),
            crop_offset=(1, 1, 1),
            full_shape=(10, 10, 10),
            crop_affine=affine,
            expected_full_affine=wrong_full,
        )


# ---------------------------------------------------------------------------
# 3. Report parsing & per-branch exclusion logic
# ---------------------------------------------------------------------------


def test_parse_radiology_report_extracts_spatial_laterality_and_size_cues() -> None:
    meta = parse_radiology_report(
        "Large 3.2 x 2.1 cm enhancing mass in the left frontoparietal lobe with edema."
    )
    assert meta.available is True
    assert meta.parseable is True
    assert meta.laterality == "left"
    assert "frontoparietal" in meta.location_cues
    assert "3.2 x 2.1 cm" in meta.size_cues
    assert "large" in meta.size_cues
    assert meta.parse_error is None

    bi_meta = parse_radiology_report("Mass involving left and right thalamus.")
    assert bi_meta.parseable is True
    assert bi_meta.laterality == "bilateral"
    assert "thalamus" in bi_meta.location_cues

    # Contralateral ventricle compression must NOT flip lesion laterality to bilateral.
    vent_meta = parse_radiology_report(
        "The lesion area is in the left frontal and parietal lobes. "
        "Ventricular compression causes enlargement of the right ventricle."
    )
    assert vent_meta.parseable is True
    assert vent_meta.laterality == "left"
    assert vent_meta.location_cues == ("frontal", "parietal")

    # Negated ventricular compression boilerplate alone provides no spatial anchor.
    neg_meta = parse_radiology_report(
        "The lesion area is in the brain with mixed signals. "
        "Ventricular compression is not observed."
    )
    assert neg_meta.available is True
    assert neg_meta.parseable is False
    assert neg_meta.parse_error == "no_spatial_or_laterality_cues"


def test_textbrats_nested_flair_text_layout_discovery(tmp_path: Path) -> None:
    brats_dir = tmp_path / "brats"
    text_dir = tmp_path / "textbrats"
    case_id = "BraTS20_Training_006"
    _populate_mock_mri_case(brats_dir, case_id)
    report_dir = text_dir / "TextBraTSData" / case_id
    report_dir.mkdir(parents=True)
    (report_dir / f"{case_id}_flair_text.txt").write_text(
        "The lesion area is in the left frontal lobe. "
        "Ventricular compression deforms the right ventricle.",
        encoding="utf-8",
    )
    record = audit_case(case_id, "train", brats_dir, text_dir)
    assert record.report.available is True
    assert record.report.parseable is True
    assert record.report.laterality == "left"
    assert record.report.location_cues == ("frontal",)
    assert (record.eligibility.branch_a, record.eligibility.branch_b, record.eligibility.branch_c) == (
        True,
        True,
        True,
    )


@pytest.mark.parametrize(
    ("filename", "raw_bytes", "expected_reason_prefix"),
    [
        ("empty.txt", b"   \n\t  ", "unparseable_report:empty_report"),
        ("na.txt", b"N/A", "unparseable_report:placeholder_report_text"),
        ("nocues.txt", b"Surveillance follow-up scan performed.", "unparseable_report:no_spatial_or_laterality_cues"),
        ("badutf8.txt", b"\xff\xfe\x00\x01", "unparseable_report:unicode_decode_error"),
        ("badjson.json", b"{invalid json", "unparseable_report:invalid_json"),
    ],
)
def test_missing_or_unparseable_report_excludes_a_and_b_but_keeps_c(
    tmp_path: Path,
    filename: str,
    raw_bytes: bytes,
    expected_reason_prefix: str,
) -> None:
    brats_dir = tmp_path / "brats"
    text_dir = tmp_path / "textbrats"
    text_dir.mkdir()
    case_id = "BraTS20_Training_010"
    _populate_mock_mri_case(brats_dir, case_id)

    ext = Path(filename).suffix
    (text_dir / f"{case_id}{ext}").write_bytes(raw_bytes)

    record = audit_case(case_id, "train", brats_dir, text_dir)
    assert record.mri_complete is True
    assert record.report.available is True
    assert record.report.parseable is False
    assert record.eligibility.branch_a is False
    assert record.eligibility.branch_b is False
    assert record.eligibility.branch_c is True
    assert any(r.startswith(expected_reason_prefix) for r in record.eligibility.exclusion_reasons)


def test_missing_report_file_and_incomplete_mri_eligibility_matrix(tmp_path: Path) -> None:
    brats_dir = tmp_path / "brats"
    text_dir = tmp_path / "textbrats"
    text_dir.mkdir()

    # Case 1: complete MRI + missing report -> A=False, B=False, C=True.
    _populate_mock_mri_case(brats_dir, "C_MISS_TXT")
    rec_miss_txt = audit_case("C_MISS_TXT", "val", brats_dir, text_dir)
    assert (rec_miss_txt.eligibility.branch_a, rec_miss_txt.eligibility.branch_b, rec_miss_txt.eligibility.branch_c) == (False, False, True)
    assert "missing_report" in rec_miss_txt.eligibility.exclusion_reasons

    # Case 2: missing flair + seg present + valid report -> A=True, B=False, C=False.
    _populate_mock_mri_case(brats_dir, "C_MISS_FLAIR", modalities=("t1", "t1ce", "t2", "seg"))
    (text_dir / "C_MISS_FLAIR.txt").write_text("Right temporal lesion, 2.5 cm.", encoding="utf-8")
    rec_miss_flair = audit_case("C_MISS_FLAIR", "val", brats_dir, text_dir)
    assert (rec_miss_flair.eligibility.branch_a, rec_miss_flair.eligibility.branch_b, rec_miss_flair.eligibility.branch_c) == (True, False, False)
    assert "missing_flair" in rec_miss_flair.eligibility.exclusion_reasons

    # Case 3: zero-byte t1 file + valid report -> A=True, B=False, C=False.
    _populate_mock_mri_case(brats_dir, "C_ZERO_T1")
    (brats_dir / "C_ZERO_T1" / "C_ZERO_T1_t1.nii.gz").write_bytes(b"")
    (text_dir / "C_ZERO_T1.txt").write_text("Left occipital mass.", encoding="utf-8")
    rec_zero_t1 = audit_case("C_ZERO_T1", "test", brats_dir, text_dir)
    assert rec_zero_t1.modality_exists["t1"] is False
    assert (rec_zero_t1.eligibility.branch_a, rec_zero_t1.eligibility.branch_b, rec_zero_t1.eligibility.branch_c) == (True, False, False)

    # Case 4: missing seg + all 4 inputs + valid report -> A=False, B=False, C=False.
    _populate_mock_mri_case(brats_dir, "C_MISS_SEG", modalities=("t1", "t1ce", "t2", "flair"))
    (text_dir / "C_MISS_SEG.txt").write_text("Right parietal focal lesion.", encoding="utf-8")
    rec_miss_seg = audit_case("C_MISS_SEG", "test", brats_dir, text_dir)
    assert (rec_miss_seg.eligibility.branch_a, rec_miss_seg.eligibility.branch_b, rec_miss_seg.eligibility.branch_c) == (False, False, False)
    assert "missing_seg" in rec_miss_seg.eligibility.exclusion_reasons

    # Direct helper check: complete MRI + valid JSON report -> all True.
    valid_json_id = "C_VALID_JSON"
    _populate_mock_mri_case(brats_dir, valid_json_id)
    (text_dir / f"{valid_json_id}.json").write_text(
        json.dumps({"report": "Midline corpus callosum lesion, moderate size."}),
        encoding="utf-8",
    )
    rec_json = audit_case(valid_json_id, "train", brats_dir, text_dir)
    assert (rec_json.eligibility.branch_a, rec_json.eligibility.branch_b, rec_json.eligibility.branch_c) == (True, True, True)
    assert rec_json.eligibility.exclusion_reasons == ()

    # Duplicate report files (.txt and .json) -> unparseable ambiguity excludes A & B, keeps C.
    ambig_id = "C_AMBIG"
    _populate_mock_mri_case(brats_dir, ambig_id)
    (text_dir / f"{ambig_id}.txt").write_text("Left frontal tumor.", encoding="utf-8")
    (text_dir / f"{ambig_id}.json").write_text(json.dumps({"report": "Left frontal tumor."}), encoding="utf-8")
    rec_ambig = audit_case(ambig_id, "train", brats_dir, text_dir)
    assert (rec_ambig.eligibility.branch_a, rec_ambig.eligibility.branch_b, rec_ambig.eligibility.branch_c) == (False, False, True)
    assert any("ambiguous_multiple_report_files" in r for r in rec_ambig.eligibility.exclusion_reasons)

    # Pure unit test for compute_branch_eligibility directly.
    all_exist = {m: True for m in ALL_MRI_MODALITIES}
    e = compute_branch_eligibility(all_exist, ReportMetadata(available=False, parseable=False))
    assert (e.branch_a, e.branch_b, e.branch_c) == (False, False, True)


# ---------------------------------------------------------------------------
# 4. End-to-end audit manifest locking, SHA-256 verification, and CSV export
# ---------------------------------------------------------------------------


def test_run_audit_exports_locked_manifest_and_csv_and_detects_tampering(tmp_path: Path) -> None:
    brats_dir = tmp_path / "raw" / "brats"
    text_dir = tmp_path / "raw" / "textbrats"
    out_dir_1 = tmp_path / "out1"
    out_dir_2 = tmp_path / "out2"
    text_dir.mkdir(parents=True)

    splits = {
        "train": ["CASE_001", "CASE_002"],
        "val": ["CASE_003"],
        "test": ["CASE_004"],
    }
    expected_counts = {"train": 2, "val": 1, "test": 1}

    # CASE_001: complete + valid report -> A,B,C
    _populate_mock_mri_case(brats_dir, "CASE_001")
    (text_dir / "CASE_001.txt").write_text("Left frontal 2.0 cm lesion.", encoding="utf-8")
    # CASE_002: complete + missing report -> C only
    _populate_mock_mri_case(brats_dir, "CASE_002")
    # CASE_003: complete + unparseable report -> C only
    _populate_mock_mri_case(brats_dir, "CASE_003")
    (text_dir / "CASE_003.txt").write_text("N/A", encoding="utf-8")
    # CASE_004: missing t2 + valid report -> A only
    _populate_mock_mri_case(brats_dir, "CASE_004", modalities=("t1", "t1ce", "flair", "seg"))
    (text_dir / "CASE_004.txt").write_text("Right cerebellar mass.", encoding="utf-8")

    # Snapshot raw directory file listing to verify read-only behavior.
    raw_before = sorted(p.relative_to(tmp_path / "raw").as_posix() for p in (tmp_path / "raw").rglob("*"))

    manifest_1, _records_1, mpath_1, cpath_1 = run_audit(
        splits=splits,
        brats_dir=brats_dir,
        textbrats_dir=text_dir,
        output_dir=out_dir_1,
        expected_counts=expected_counts,
    )
    manifest_2, _records_2, _mpath_2, _cpath_2 = run_audit(
        splits=splits,
        brats_dir=brats_dir,
        textbrats_dir=text_dir,
        output_dir=out_dir_2,
        expected_counts=expected_counts,
    )

    raw_after = sorted(p.relative_to(tmp_path / "raw").as_posix() for p in (tmp_path / "raw").rglob("*"))
    assert raw_before == raw_after
    assert mpath_1.name == MANIFEST_FILENAME
    assert cpath_1.name == AUDIT_CSV_FILENAME
    assert manifest_1["manifest_sha256"] == manifest_2["manifest_sha256"]
    assert verify_manifest_integrity(mpath_1) is True

    overall = manifest_1["payload"]["branch_eligibility_counts"]["overall"]  # type: ignore[index]
    assert overall == {"branch_a": 2, "branch_b": 1, "branch_c": 3}

    # Check CSV schema and rows.
    with cpath_1.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert tuple(rows[0].keys()) == AUDIT_CSV_COLUMNS
    assert len(rows) == 4
    by_id = {row["case_id"]: row for row in rows}
    assert by_id["CASE_001"]["branch_b_eligible"] == "True"
    assert by_id["CASE_002"]["branch_a_eligible"] == "False"
    assert by_id["CASE_002"]["branch_c_eligible"] == "True"
    assert by_id["CASE_003"]["branch_a_eligible"] == "False"
    assert by_id["CASE_003"]["branch_c_eligible"] == "True"
    assert by_id["CASE_004"]["branch_a_eligible"] == "True"
    assert by_id["CASE_004"]["branch_c_eligible"] == "False"

    # Tampering must be detected by SHA-256 verification.
    tampered = json.loads(mpath_1.read_text(encoding="utf-8"))
    tampered["payload"]["split_ids"]["train"].append("INJECTED_CASE")
    tampered_path = tmp_path / "tampered_manifest.json"
    tampered_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 integrity check FAILED"):
        verify_manifest_integrity(tampered_path)

    # CLI test using --splits-json.
    splits_json = tmp_path / "splits.json"
    splits_json.write_text(json.dumps(splits), encoding="utf-8")
    cli_out = tmp_path / "cli_out"
    rc = audit_main(
        [
            "--brats-dir",
            str(brats_dir),
            "--textbrats-dir",
            str(text_dir),
            "--splits-json",
            str(splits_json),
            "--output-dir",
            str(cli_out),
            "--expected-train",
            "2",
            "--expected-val",
            "1",
            "--expected-test",
            "1",
        ]
    )
    assert rc == 0
    assert verify_manifest_integrity(cli_out / MANIFEST_FILENAME) is True


def test_brats355_documented_seg_alias_resolved_read_only(tmp_path: Path) -> None:
    brats_dir = tmp_path / "brats"
    text_dir = tmp_path / "textbrats"
    case_id = "BraTS20_Training_355"
    case_dir = _populate_mock_mri_case(
        brats_dir, case_id, modalities=("t1", "t1ce", "t2", "flair"), ext=".nii"
    )
    (case_dir / "W39_1998.09.19_Segm.nii").write_bytes(b"mock-seg-bytes")
    rep_dir = text_dir / "TextBraTSData" / case_id
    rep_dir.mkdir(parents=True)
    (rep_dir / f"{case_id}_flair_text.txt").write_text(
        "The lesion area is in the right temporal lobe.", encoding="utf-8"
    )

    rec = audit_case(case_id, "train", brats_dir, text_dir)
    assert rec.mri_complete is True
    assert rec.alias_used == "W39_1998.09.19_Segm.nii"
    assert rec.modality_aliases["seg"] == "W39_1998.09.19_Segm.nii"
    assert rec.modality_aliases["flair"] is None
    assert rec.modalities.seg is not None and rec.modalities.seg.name == "W39_1998.09.19_Segm.nii"
    assert (rec.eligibility.branch_a, rec.eligibility.branch_b, rec.eligibility.branch_c) == (
        True,
        True,
        True,
    )
    assert rec.to_csv_row()["alias_used"] == "W39_1998.09.19_Segm.nii"
    # Canonical BraTS20_Training_355_seg.nii must NOT have been created in raw data.
    assert not (case_dir / f"{case_id}_seg.nii").exists()


def test_stratified_split_generator_exact_counts_and_determinism(tmp_path: Path) -> None:
    from src.data.audit_splits import load_splits_from_json
    from src.data.create_splits import generate_splits, write_splits_json

    case_ids = [f"BraTS20_Training_{i:03d}" for i in range(1, 370)]
    csv_path = tmp_path / "name_mapping.csv"
    lines = ["Grade,BraTS_2020_subject_ID"]
    for i, cid in enumerate(case_ids):
        grade = "HGG" if i < 293 else "LGG"
        lines.append(f"{grade},{cid}")
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    p1 = generate_splits(case_ids, seed=42, name_mapping_csv=csv_path)
    p2 = generate_splits(case_ids, seed=42, name_mapping_csv=csv_path)
    assert p1["splits_sha256"] == p2["splits_sha256"]
    assert p1["split_counts"] == {"train": 220, "val": 55, "test": 94}
    assert p1["stratified_by"] == "Grade"
    by_split = p1["grade_counts_by_split"]
    assert sum(by_split["train"].values()) == 220  # type: ignore[index]
    assert sum(by_split["val"].values()) == 55  # type: ignore[index]
    assert sum(by_split["test"].values()) == 94  # type: ignore[index]
    assert sum(by_split[s]["HGG"] for s in ("train", "val", "test")) == 293  # type: ignore[index]
    assert sum(by_split[s]["LGG"] for s in ("train", "val", "test")) == 76  # type: ignore[index]

    # Enriched configs/splits.json must load cleanly in audit_splits.load_splits_from_json.
    out_json = write_splits_json(p1, tmp_path / "splits.json")
    loaded = load_splits_from_json(out_json)
    assert {k: len(v) for k, v in loaded.items()} == {"train": 220, "val": 55, "test": 94}

    # Missing CSV falls back deterministically with an explicit warning.
    fb = generate_splits(case_ids, seed=42, name_mapping_csv=tmp_path / "missing.csv")
    assert fb["stratified_by"] is None
    assert len(fb["warnings"]) == 1  # type: ignore[arg-type]
