"""Phase 3 unit & integration tests for Branch C data loading, training, eval, and metrics.

Uses synthetic NIfTI files and temporary manifests in ``tmp_path``; never modifies ``data/raw/``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import torch

from src.contracts.case_data import pad_mask_for_case
from src.data.audit_splits import run_audit
from src.data.brats_dataset import (
    BRANCH_C_CHANNEL_ORDER,
    BraTSManifestDataset,
    compute_reproducible_crop_box,
    map_brats_labels,
    zscore_normalize_foreground,
)
from src.eval.evaluate_branch_c import evaluate_branch_c
from src.eval.metrics import compute_dice, compute_hd95_mm, compute_iou, compute_segmentation_metrics
from src.models.unet3d import ResUNet3D
from src.train.train_branch_c import BranchCTrainConfig, DiceBCELoss, train_branch_c
from src.utils.reproducibility import seed_everything


def _write_synthetic_brats_env(tmp_path: Path) -> tuple[Path, Path]:
    """Create 2 train (one with BraTS20_Training_355 alias) + 1 val + 1 test synthetic NIfTI."""
    brats_dir = tmp_path / "raw" / "brats"
    text_dir = tmp_path / "raw" / "textbrats"
    text_dir.mkdir(parents=True)

    affine = np.diag([1.0, 1.5, 2.0, 1.0]).astype(np.float64)
    affine[:3, 3] = [-30.0, -35.0, -20.0]
    shape = (72, 72, 72)

    specs = [
        ("BraTS20_Training_001", "train", False),
        ("BraTS20_Training_355", "train", True),
        ("BraTS20_Training_002", "val", False),
        ("BraTS20_Training_003", "test", False),
    ]
    splits: dict[str, list[str]] = {"train": [], "val": [], "test": []}

    rng = np.random.default_rng(123)
    grid_i, grid_j, grid_k = np.indices(shape)
    brain = ((grid_i - 36) ** 2 + (grid_j - 36) ** 2 + (grid_k - 36) ** 2) <= 28 ** 2
    tumor = ((grid_i - 36) ** 2 + (grid_j - 36) ** 2 + (grid_k - 36) ** 2) <= 8 ** 2
    core = ((grid_i - 36) ** 2 + (grid_j - 36) ** 2 + (grid_k - 36) ** 2) <= 5 ** 2
    et = ((grid_i - 36) ** 2 + (grid_j - 36) ** 2 + (grid_k - 36) ** 2) <= 3 ** 2

    seg_data = np.zeros(shape, dtype=np.uint8)
    seg_data[tumor] = 2
    seg_data[core] = 1
    seg_data[et] = 4

    # Distinct intensity offsets per modality verify fixed (t1, t1ce, t2, flair) channel order.
    channel_scales = {"t1": 100.0, "t1ce": 200.0, "t2": 300.0, "flair": 400.0}

    for cid, split, use_alias in specs:
        splits[split].append(cid)
        cdir = brats_dir / cid
        cdir.mkdir(parents=True)
        for mod, base in channel_scales.items():
            vol = np.zeros(shape, dtype=np.float32)
            noise = rng.normal(loc=0.0, scale=10.0, size=shape).astype(np.float32)
            vol[brain] = base + noise[brain]
            vol[tumor] += 50.0
            nib.save(nib.Nifti1Image(vol, affine), str(cdir / f"{cid}_{mod}.nii"))

        seg_name = "W39_1998.09.19_Segm.nii" if use_alias else f"{cid}_seg.nii"
        nib.save(nib.Nifti1Image(seg_data, affine), str(cdir / seg_name))

        rdir = text_dir / "TextBraTSData" / cid
        rdir.mkdir(parents=True)
        (rdir / f"{cid}_flair_text.txt").write_text(
            "The lesion area is in the left frontal lobe.", encoding="utf-8"
        )

    _manifest, _records, manifest_path, _csv = run_audit(
        splits=splits,
        brats_dir=brats_dir,
        textbrats_dir=text_dir,
        output_dir=tmp_path / "audit_out",
        expected_counts={"train": 2, "val": 1, "test": 1},
    )
    return manifest_path, tmp_path / "raw"


# ---------------------------------------------------------------------------
# 1. Preprocessing, label mapping, channel order, alias, CaseData round-trip
# ---------------------------------------------------------------------------


def test_label_mapping_and_foreground_zscore() -> None:
    seg = np.array([[[0, 1], [2, 4]], [[0, 0], [1, 2]]], dtype=np.uint8)
    wt = map_brats_labels(seg, target="wt")
    tc = map_brats_labels(seg, target="tc")
    et = map_brats_labels(seg, target="et")
    multi = map_brats_labels(seg, target="wt_tc_et")

    assert wt.shape == (1, 2, 2, 2)
    assert np.array_equal(wt[0], (seg > 0).astype(np.float32))
    assert np.array_equal(tc[0], np.isin(seg, (1, 4)).astype(np.float32))
    assert np.array_equal(et[0], (seg == 4).astype(np.float32))
    assert multi.shape == (3, 2, 2, 2)

    bad_seg = seg.copy()
    bad_seg[0, 0, 0] = 3
    with pytest.raises(ValueError, match="Unexpected BraTS segmentation labels"):
        map_brats_labels(bad_seg, target="wt")

    vol = np.zeros((10, 10, 10), dtype=np.float32)
    vol[2:8, 2:8, 2:8] = np.arange(216, dtype=np.float32).reshape(6, 6, 6) + 1.0
    norm = zscore_normalize_foreground(vol)
    fg = vol != 0
    assert np.all(norm[~fg] == 0.0)
    assert math.isclose(float(norm[fg].mean()), 0.0, abs_tol=1e-5)
    assert math.isclose(float(norm[fg].std()), 1.0, abs_tol=1e-5)

    # Constant non-zero foreground must not produce NaN/Inf.
    const_vol = np.zeros((6, 6, 6), dtype=np.float32)
    const_vol[1:4, 1:4, 1:4] = 5.0
    const_norm = zscore_normalize_foreground(const_vol)
    assert np.all(np.isfinite(const_norm))
    assert np.all(const_norm == 0.0)


def test_dataset_channel_order_alias_roundtrip_and_zero_leakage(tmp_path: Path) -> None:
    manifest_path, _raw_dir = _write_synthetic_brats_env(tmp_path)
    assert BRANCH_C_CHANNEL_ORDER == ("t1", "t1ce", "t2", "flair")

    ds_train = BraTSManifestDataset(
        manifest_path,
        split="train",
        crop_shape=(64, 64, 64),
        target="wt",
        crop_mode="train_tumor_centered",
        seed=42,
    )
    assert len(ds_train) == 2

    # Confirm BraTS20_Training_355 loaded via its documented seg alias.
    by_id = {sample["case_data"].case_id: sample for sample in (ds_train[0], ds_train[1])}  # type: ignore[union-attr]
    sample_355 = by_id["BraTS20_Training_355"]
    assert sample_355["alias_used"] == "W39_1998.09.19_Segm.nii"
    assert sample_355["image"].shape == (4, 64, 64, 64)  # type: ignore[union-attr]
    assert sample_355["mask"].shape == (1, 64, 64, 64)  # type: ignore[union-attr]

    # Exact CaseData crop -> pad round-trip back to full NIfTI volume space.
    case_355 = sample_355["case_data"]
    crop_mask = sample_355["mask"][0].numpy().astype(np.uint8)  # type: ignore[index]
    padded = pad_mask_for_case(crop_mask, case_355, crop_affine=sample_355["crop_affine"])  # type: ignore[arg-type]
    assert padded.mask.shape == case_355.full_shape  # type: ignore[union-attr]
    np.testing.assert_allclose(padded.affine, case_355.affine_array, rtol=0.0, atol=1e-12)  # type: ignore[union-attr]

    # Zero-leakage guard: val/test must reject tumor-centered crops.
    with pytest.raises(ValueError, match="Zero-leakage violation"):
        compute_reproducible_crop_box(
            (72, 72, 72),
            (64, 64, 64),
            mode="train_tumor_centered",
            split="val",
        )
    with pytest.raises(ValueError, match="Zero-leakage violation"):
        BraTSManifestDataset(
            manifest_path,
            split="test",
            crop_shape=(64, 64, 64),
            crop_mode="train_tumor_centered",
        )

    # Tampered manifest must be rejected by dataset loader.
    tampered_path = tmp_path / "tampered.json"
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    data["payload"]["split_ids"]["train"].append("LEAK")
    tampered_path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 integrity check FAILED"):
        BraTSManifestDataset(tampered_path, split="train", crop_shape=(64, 64, 64))


# ---------------------------------------------------------------------------
# 2. Metrics (Dice, IoU, anisotropic HD95)
# ---------------------------------------------------------------------------


def test_segmentation_metrics_dice_iou_and_anisotropic_hd95() -> None:
    gt = np.zeros((20, 20, 20), dtype=np.uint8)
    gt[5:11, 5:11, 5:11] = 1

    # Identical masks -> Dice=1, IoU=1, HD95=0.
    m_perf = compute_segmentation_metrics(gt, gt, voxel_spacing=(1.0, 2.0, 3.0))
    assert m_perf["dice"] == 1.0
    assert m_perf["iou"] == 1.0
    assert m_perf["hd95_mm"] == 0.0
    assert math.isclose(float(m_perf["gt_volume_mm3"]), 216 * 6.0, rel_tol=1e-9)

    # Shift by 1 voxel along z (spacing 3.0 mm) -> max/95th surface distance == 3.0 mm.
    shifted = np.zeros_like(gt)
    shifted[5:11, 5:11, 6:12] = 1
    hd95 = compute_hd95_mm(shifted, gt, voxel_spacing=(1.0, 2.0, 3.0))
    assert math.isclose(hd95, 3.0, abs_tol=1e-5)

    # Disjoint masks -> Dice=0, IoU=0.
    disjoint = np.zeros_like(gt)
    disjoint[14:18, 14:18, 14:18] = 1
    assert compute_dice(disjoint, gt) == 0.0
    assert compute_iou(disjoint, gt) == 0.0

    # Empty conventions.
    empty = np.zeros_like(gt)
    assert compute_dice(empty, empty) == 1.0
    assert compute_hd95_mm(empty, empty, (1.0, 1.0, 1.0)) == 0.0
    assert compute_dice(empty, gt) == 0.0
    assert math.isinf(compute_hd95_mm(empty, gt, (1.0, 1.0, 1.0)))


# ---------------------------------------------------------------------------
# 3. Training loss decrease & end-to-end synthetic train -> eval -> STL
# ---------------------------------------------------------------------------


def test_one_step_dice_bce_training_loss_decreases() -> None:
    seed_everything(42)
    model = ResUNet3D(in_channels=4, out_channels=1, norm_type="instance", dropout_p=0.1)
    model.train()
    criterion = DiceBCELoss(dice_weight=0.5, bce_weight=0.5)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3)

    x = torch.randn((1, 4, 64, 64, 64), dtype=torch.float32)
    y = torch.zeros((1, 1, 64, 64, 64), dtype=torch.float32)
    y[:, :, 24:40, 24:40, 24:40] = 1.0

    loss_before = float(criterion(model(x), y).item())
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        loss = criterion(model(x), y)
        loss.backward()
        opt.step()
    loss_after = float(criterion(model(x), y).item())
    assert math.isfinite(loss_before) and math.isfinite(loss_after)
    assert loss_after < loss_before


def test_end_to_end_synthetic_train_and_eval_exports_artifacts(tmp_path: Path) -> None:
    manifest_path, _raw_dir = _write_synthetic_brats_env(tmp_path)
    out_dir = tmp_path / "phase3_out"

    cfg = BranchCTrainConfig(
        manifest_path=manifest_path.as_posix(),
        output_dir=out_dir.as_posix(),
        seed=42,
        epochs=1,
        batch_size=1,
        lr=1e-3,
        crop_shape=(64, 64, 64),
        dropout_p=0.2,
        device="cpu",
        smoke_test=True,
    )
    train_summary = train_branch_c(cfg)
    ckpt_path = Path(str(train_summary["best_checkpoint"]))
    assert ckpt_path.is_file()
    assert (out_dir / "train_config.json").is_file()
    assert (out_dir / "metrics_history.csv").is_file()

    eval_summary = evaluate_branch_c(
        checkpoint_path=ckpt_path,
        manifest_path=manifest_path,
        split="val",
        output_dir=out_dir,
        mc_samples=2,
        n_mesh_cases=1,
        device_pref="cpu",
    )
    assert eval_summary["evaluated_cases"] == 1
    assert (out_dir / "eval_val_per_case.csv").is_file()
    assert (out_dir / "eval_val_summary.json").is_file()
    # Either a mesh was exported across all 3 levels OR empty prediction was honestly logged.
    n_exported = len(eval_summary["mesh_reconstructions"])  # type: ignore[arg-type]
    n_skipped = len(eval_summary["mesh_skipped"])  # type: ignore[arg-type]
    assert n_exported + n_skipped == 1
    if n_exported == 1:
        assert len(eval_summary["mesh_reconstructions"][0]["levels"]) == 3  # type: ignore[index]
