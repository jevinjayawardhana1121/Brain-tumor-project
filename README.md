# Text-Guided 3D Brain Tumour Segmentation & Deterministic STL Mesh Reconstruction

Decoupled 3-worker pipeline evaluated on **BraTS 2020 + TextBraTS** (369 paired training cases, fixed stratified **220 train / 55 val / 94 test** split, seed `42`).

## Repository Layout
- `configs/` — `splits.json` (locked stratified 220/55/94 IDs), `mesh_smoothing.json` (3 explicit smoothing levels: `raw`/`none`, `light` Taubin-10, `moderate` Taubin-30).
- `src/contracts/case_data.py` — immutable `CaseData` contract and lossless `crop_volume()` / `pad_mask_to_full_space()` helpers.
- `src/data/` — `create_splits.py`, `audit_splits.py` (zero-leakage audit + `BraTS20_Training_355` read-only alias + TextBraTS layout/boilerplate fix), `brats_dataset.py` (fixed `T1, T1ce, T2, FLAIR` order, foreground z-score, WT/TC/ET label mapping).
- `src/models/` — `i3d_inflation.py` (2D ResNet-18 → 3D encoder inflation), `unet3d.py` (`ResUNet3D` for `in_channels` ∈ `{1, 4, 5}`, MC Dropout, optional CIN flag).
- `src/mesh/reconstruct.py` — Worker 3 full-space un-cropping, connected-component filtering, deterministic Marching Cubes, 3-level Taubin/Laplacian smoothing, binary STL export + volume validation.
- `src/train/train_branch_c.py` — Branch C training loop (`DiceBCELoss`, `AdamW`, cosine LR, AMP, best-val-Dice checkpointing).
- `src/eval/metrics.py` & `src/eval/evaluate_branch_c.py` — Dice, IoU, anisotropic HD95 (mm), MC Dropout epistemic variance, and Worker 3 STL reconstruction.
- `src/utils/reproducibility.py` — seed locking, config hashing, SHA-256 helpers, read-only `data/raw/` write guard.
- `scripts/profile_vram.py` — single-case CUDA VRAM (or CPU RSS fallback) forward/backward profiler.
- `tests/` — synthetic unit/integration tests for Phases 1–3 (`43/43` passing).
- `artifacts/week8/` — SHA-256 locked `locked_split_manifest.json`, `data_audit_log.csv` (369 rows), and `vram_profile_64_cpu.json`.

## Data Governance (Read-Only `data/raw/`)
- Never commit, rename, or modify files inside `data/raw/`.
- Place datasets at:
  - `data/raw/brats20/BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData/`
  - `data/raw/textbrats/TextBraTSData/`
- **Documented upstream alias:** `BraTS20_Training_355` keeps its original `W39_1998.09.19_Segm.nii` untouched; `audit_splits.py` and `brats_dataset.py` resolve it read-only and log `alias_used`.
- **Report audit:** `368/369` TextBraTS reports are parseable; `BraTS20_Training_278` lacks spatial/laterality cues and is excluded from Branches A & B while remaining eligible for Branch C (`train`: 219 A/B, 220 C; `val`: 55 A/B/C; `test`: 94 A/B/C).

## Locked Checksums (`seed=42`, `stratified_by="Grade"`)
- `configs/splits.json` (`splits_sha256`): `5800cc79e011424ece99d2ccc227524ed41316cf8c16b06d9ce3d0252b1ce275`
- `artifacts/week8/locked_split_manifest.json` (`manifest_sha256`): `612debc0199f1ade265c740fab9718386c29bf3f8937428432f06cd7080ee3f7`

## Google Colab Quickstart
```bash
git clone https://github.com/jevinjayawardhana1121/Brain-tumor-project.git
cd Brain-tumor-project
pip install -r requirements.txt
pytest -v

# Profile VRAM before training Branch C (worst-case 5-channel Branch B or 4-channel Branch C)
python -m scripts.profile_vram --in-channels 4 --shape 128 128 128 --amp --output-json artifacts/phase3_branch_c/vram_profile.json

# Train Branch C (after linking/downloading BraTS 2020 + TextBraTS into data/raw/)
python -m src.train.train_branch_c \
  --manifest artifacts/week8/locked_split_manifest.json \
  --output-dir artifacts/phase3_branch_c \
  --epochs 100 \
  --batch-size 1 \
  --crop-shape 128 128 128 \
  --lr 1e-4 \
  --seed 42 \
  --amp

# Evaluate Branch C + export 3-level STL meshes
python -m src.eval.evaluate_branch_c \
  --checkpoint artifacts/phase3_branch_c/best_checkpoint.pt \
  --manifest artifacts/week8/locked_split_manifest.json \
  --split test \
  --mc-samples 10 \
  --n-mesh-cases 5 \
  --output-dir artifacts/phase3_branch_c
```
