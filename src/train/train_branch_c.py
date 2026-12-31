"""Phase 3: Branch C (4-channel MRI-only baseline) training loop.

Uses ``ResUNet3D(in_channels=4, out_channels=1)``, combined ``Dice + BCEWithLogitsLoss``,
``AdamW``, fixed random seed (default ``42``), SHA-256 manifest verification,
checkpoint resume support, and best-validation-Dice checkpointing. Keeps ``data/raw/``
strictly read-only.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence, cast

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

if __package__ in (None, ""):
    _repo_root = Path(__file__).resolve().parents[2]
    if str(_repo_root) not in sys.path:
        sys.path.insert(0, str(_repo_root))

from src.data.brats_dataset import (
    BRANCH_C_CHANNEL_ORDER,
    DEFAULT_MANIFEST_PATH,
    BraTSManifestDataset,
    collate_case_batch,
)
from src.eval.metrics import compute_dice
from src.models.i3d_inflation import inflate_resnet18_encoder_into_unet3d
from src.models.unet3d import NormType, ResUNet3D
from src.utils.reproducibility import (
    assert_not_under_raw_data,
    get_git_info,
    hash_config,
    seed_everything,
    write_json,
)

DEFAULT_OUTPUT_DIR = Path("artifacts/phase3_branch_c")
DEFAULT_SMOKE_OUTPUT_DIR = Path("artifacts/phase3_branch_c/smoke_test")


class DiceBCELoss(nn.Module):
    """Combined soft binary Dice loss + BCEWithLogitsLoss."""

    def __init__(
        self,
        *,
        dice_weight: float = 0.5,
        bce_weight: float = 0.5,
        smooth: float = 1.0,
    ) -> None:
        super().__init__()
        if dice_weight < 0.0 or bce_weight < 0.0 or (dice_weight + bce_weight) <= 0.0:
            raise ValueError("dice_weight and bce_weight must be >= 0 with positive sum")
        if smooth <= 0.0:
            raise ValueError(f"smooth must be > 0, got {smooth}")
        self.dice_weight = float(dice_weight)
        self.bce_weight = float(bce_weight)
        self.smooth = float(smooth)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if logits.shape != targets.shape:
            raise ValueError(
                f"Shape mismatch in DiceBCELoss: logits={tuple(logits.shape)}, "
                f"targets={tuple(targets.shape)}"
            )
        targets_f = targets.to(dtype=logits.dtype)
        bce = F.binary_cross_entropy_with_logits(logits, targets_f)

        probs = torch.sigmoid(logits)
        spatial_dims = tuple(range(2, logits.ndim))
        inter = (probs * targets_f).sum(dim=spatial_dims)
        denom = probs.sum(dim=spatial_dims) + targets_f.sum(dim=spatial_dims)
        dice_score = (2.0 * inter + self.smooth) / (denom + self.smooth)
        dice_loss = 1.0 - dice_score.mean()

        return self.dice_weight * dice_loss + self.bce_weight * bce


@dataclass(frozen=True, slots=True)
class BranchCTrainConfig:
    """Immutable hyperparameter and runtime configuration for Branch C."""

    manifest_path: str
    output_dir: str
    seed: int = 42
    epochs: int = 100
    batch_size: int = 1
    lr: float = 1e-4
    weight_decay: float = 1e-5
    dice_weight: float = 0.5
    bce_weight: float = 0.5
    crop_shape: tuple[int, int, int] = (128, 128, 128)
    dropout_p: float = 0.2
    norm_type: NormType = "instance"
    amp: bool = False
    device: str = "auto"
    num_workers: int = 0
    max_train_cases: int | None = None
    max_val_cases: int | None = None
    resnet18_weights: str | None = None
    smoke_test: bool = False
    threshold: float = 0.5
    resume: str | None = None


def _resolve_device(pref: str) -> torch.device:
    if pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if pref == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Requested --device cuda, but CUDA is unavailable")
        return torch.device("cuda")
    if pref == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported device: {pref!r}")


def _resolve_resume_path(resume_arg: str, output_dir: Path) -> Path:
    if resume_arg.strip().lower() == "auto":
        candidate = output_dir / "last_checkpoint.pt"
        if not candidate.is_file():
            raise FileNotFoundError(f"--resume auto requested, but checkpoint not found: {candidate}")
        return candidate
    path = Path(resume_arg)
    if not path.is_file():
        raise FileNotFoundError(f"Resume checkpoint not found: {path}")
    return path


def _save_checkpoint(
    path: Path,
    *,
    model: ResUNet3D,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    epoch: int,
    val_dice: float,
    best_val_dice: float,
    best_epoch: int,
    manifest_sha256: str,
    cfg: BranchCTrainConfig,
    cfg_sha256: str,
) -> None:
    assert_not_under_raw_data(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "branch": "branch_c",
        "epoch": int(epoch),
        "val_dice": float(val_dice),
        "best_val_dice": float(best_val_dice),
        "best_epoch": int(best_epoch),
        "manifest_sha256": manifest_sha256,
        "config": asdict(cfg),
        "config_sha256": cfg_sha256,
        "in_channels": model.in_channels,
        "out_channels": model.out_channels,
        "norm_type": model.norm_type,
        "dropout_p": model.dropout_p,
        "crop_shape": list(cfg.crop_shape),
        "channel_order": list(BRANCH_C_CHANNEL_ORDER),
        "seed": cfg.seed,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
    }
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(path)


def _write_history_files(
    *,
    output_dir: Path,
    history: list[dict[str, float | int]],
    manifest_sha256: str,
    cfg_sha256: str,
    cfg: BranchCTrainConfig,
    device: torch.device,
    use_amp: bool,
    best_epoch: int,
    best_val_dice: float,
    best_ckpt_path: Path,
    last_ckpt_path: Path,
    completed: bool,
) -> None:
    if not history:
        return
    csv_path = output_dir / "metrics_history.csv"
    tmp_csv = csv_path.with_suffix(".csv.tmp")
    with tmp_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)
    tmp_csv.replace(csv_path)

    summary: dict[str, object] = {
        "branch": "branch_c",
        "smoke_test": cfg.smoke_test,
        "completed": completed,
        "manifest_sha256": manifest_sha256,
        "config_sha256": cfg_sha256,
        "device": str(device),
        "amp_active": use_amp,
        "epochs_completed": int(history[-1]["epoch"]),
        "target_epochs": int(cfg.epochs),
        "best_epoch": best_epoch,
        "best_val_dice": best_val_dice,
        "best_checkpoint": best_ckpt_path.as_posix(),
        "last_checkpoint": last_ckpt_path.as_posix(),
        "history": history,
        "updated_utc": datetime.now(timezone.utc).isoformat(),
    }
    if completed:
        summary["completed_utc"] = summary["updated_utc"]
    write_json(output_dir / "metrics_history.json", summary)


def _load_existing_history(output_dir: Path, up_to_epoch: int) -> list[dict[str, float | int]]:
    csv_path = output_dir / "metrics_history.csv"
    if not csv_path.is_file():
        return []
    rows: list[dict[str, float | int]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for raw in reader:
            ep = int(raw["epoch"])
            if ep <= up_to_epoch:
                rows.append(
                    {
                        "epoch": ep,
                        "train_loss": float(raw["train_loss"]),
                        "train_dice": float(raw["train_dice"]),
                        "val_loss": float(raw["val_loss"]),
                        "val_dice": float(raw["val_dice"]),
                        "lr": float(raw["lr"]),
                        "epoch_sec": float(raw["epoch_sec"]),
                    }
                )
    return rows


def train_branch_c(cfg: BranchCTrainConfig) -> dict[str, object]:
    """Run reproducible Branch C training and return the final run summary dict."""
    if cfg.epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {cfg.epochs}")
    if cfg.batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {cfg.batch_size}")
    if cfg.lr <= 0.0:
        raise ValueError(f"lr must be > 0, got {cfg.lr}")
    if cfg.weight_decay < 0.0:
        raise ValueError(f"weight_decay must be >= 0, got {cfg.weight_decay}")
    if not (0.0 < cfg.threshold < 1.0):
        raise ValueError(f"threshold must be in (0, 1), got {cfg.threshold}")
    if cfg.norm_type not in ("instance", "group", "batch"):
        raise ValueError(f"Unsupported norm_type: {cfg.norm_type!r}")

    output_dir = Path(cfg.output_dir)
    assert_not_under_raw_data(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    seed_everything(cfg.seed, deterministic=True)
    device = _resolve_device(cfg.device)
    use_amp = bool(cfg.amp and device.type == "cuda")
    if cfg.amp and device.type != "cuda":
        print("NOTE: --amp requested on CPU; disabling CUDA AMP autocast.")

    train_ds = BraTSManifestDataset(
        Path(cfg.manifest_path),
        split="train",
        crop_shape=cfg.crop_shape,
        target="wt",
        crop_mode="train_tumor_centered",
        seed=cfg.seed,
        max_cases=cfg.max_train_cases,
    )
    val_ds = BraTSManifestDataset(
        Path(cfg.manifest_path),
        split="val",
        crop_shape=cfg.crop_shape,
        target="wt",
        crop_mode="center_fg",
        seed=cfg.seed,
        max_cases=cfg.max_val_cases,
    )
    assert train_ds.manifest_sha256 == val_ds.manifest_sha256
    manifest_sha256 = train_ds.manifest_sha256

    model = ResUNet3D(
        in_channels=4,
        out_channels=1,
        norm_type=cfg.norm_type,
        dropout_p=cfg.dropout_p,
    ).to(device)

    inflation_report_dict: dict[str, object] | None = None
    if cfg.resnet18_weights is not None:
        weights_path = Path(cfg.resnet18_weights)
        if not weights_path.is_file():
            raise FileNotFoundError(f"ResNet-18 weights file not found: {weights_path}")
        raw_sd = torch.load(weights_path, map_location="cpu", weights_only=True)
        inflation_report = inflate_resnet18_encoder_into_unet3d(model, raw_sd, scaling="mean")
        inflation_report_dict = inflation_report.to_dict()

    criterion = DiceBCELoss(dice_weight=cfg.dice_weight, bce_weight=cfg.bce_weight)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, cfg.epochs)
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch = 1
    best_val_dice = -1.0
    best_epoch = -1
    history: list[dict[str, float | int]] = []
    resumed_from: str | None = None

    if cfg.resume:
        ckpt_path = _resolve_resume_path(cfg.resume, output_dir)
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        ckpt_manifest = ckpt.get("manifest_sha256")
        if ckpt_manifest and ckpt_manifest != manifest_sha256:
            raise ValueError(
                f"Manifest SHA-256 mismatch on resume: checkpoint={ckpt_manifest}, current={manifest_sha256}"
            )
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if "scaler_state_dict" in ckpt:
            scaler.load_state_dict(ckpt["scaler_state_dict"])

        last_completed_epoch = int(ckpt.get("epoch", 0))
        start_epoch = last_completed_epoch + 1
        best_val_dice = float(ckpt.get("best_val_dice", ckpt.get("val_dice", -1.0)))
        best_epoch = int(ckpt.get("best_epoch", last_completed_epoch if best_val_dice >= 0 else -1))
        history = _load_existing_history(output_dir, up_to_epoch=last_completed_epoch)
        resumed_from = ckpt_path.as_posix()
        print(
            f"Resumed from {resumed_from} at epoch {start_epoch} "
            f"(target epochs={cfg.epochs}, best_val_dice={best_val_dice:.4f} @ epoch {best_epoch})"
        )

    cfg_dict = asdict(cfg)
    cfg_sha256 = hash_config(cfg_dict)
    run_meta: dict[str, object] = {
        "branch": "branch_c",
        "channel_order": list(BRANCH_C_CHANNEL_ORDER),
        "config": cfg_dict,
        "config_sha256": cfg_sha256,
        "manifest_sha256": manifest_sha256,
        "resumed_from": resumed_from,
        "start_epoch": start_epoch,
        "train_cases": len(train_ds),
        "val_cases": len(val_ds),
        "device": str(device),
        "amp_active": use_amp,
        "trainable_params": model.count_parameters(trainable_only=True),
        "i3d_inflation_report": inflation_report_dict,
        "python_version": sys.version,
        "torch_version": torch.__version__,
        "git": get_git_info(),
        "started_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_json(output_dir / "train_config.json", run_meta)

    best_ckpt_path = output_dir / "best_checkpoint.pt"
    last_ckpt_path = output_dir / "last_checkpoint.pt"

    if start_epoch > cfg.epochs:
        print(
            f"Checkpoint already at epoch {start_epoch - 1}, which meets or exceeds "
            f"target --epochs {cfg.epochs}. Nothing new to run."
        )
        return {
            "branch": "branch_c",
            "smoke_test": cfg.smoke_test,
            "completed": True,
            "manifest_sha256": manifest_sha256,
            "config_sha256": cfg_sha256,
            "device": str(device),
            "amp_active": use_amp,
            "best_epoch": best_epoch,
            "best_val_dice": best_val_dice,
            "best_checkpoint": best_ckpt_path.as_posix(),
            "last_checkpoint": last_ckpt_path.as_posix(),
            "history": history,
        }

    for epoch in range(start_epoch, cfg.epochs + 1):
        t0 = time.perf_counter()
        # Epoch-aware generator seed so resumed sessions don't repeat the exact same shuffle
        gen = torch.Generator().manual_seed(cfg.seed + epoch)
        train_loader = DataLoader(
            train_ds,
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=cfg.num_workers,
            collate_fn=collate_case_batch,
            generator=gen,
            pin_memory=(device.type == "cuda"),
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=1,
            shuffle=False,
            num_workers=cfg.num_workers,
            collate_fn=collate_case_batch,
            pin_memory=(device.type == "cuda"),
        )

        model.train()
        train_losses: list[float] = []
        train_dices: list[float] = []

        for batch in train_loader:
            images_obj = batch["image"]
            masks_obj = batch["mask"]
            if not isinstance(images_obj, torch.Tensor) or not isinstance(masks_obj, torch.Tensor):
                raise TypeError("Expected 'image' and 'mask' batch entries to be torch.Tensor")
            images = images_obj.to(device, non_blocking=True)
            masks = masks_obj.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, masks)

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at epoch {epoch}: {loss.item()}")

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_losses.append(float(loss.detach().item()))
            with torch.no_grad():
                probs = torch.sigmoid(logits).detach().float().cpu().numpy()
                gt_np = masks.detach().float().cpu().numpy()
                for b_idx in range(probs.shape[0]):
                    train_dices.append(
                        compute_dice(probs[b_idx, 0] >= cfg.threshold, gt_np[b_idx, 0] > 0.5)
                    )

        model.eval()
        val_losses: list[float] = []
        val_dices: list[float] = []
        with torch.no_grad():
            for batch in val_loader:
                images_obj = batch["image"]
                masks_obj = batch["mask"]
                if not isinstance(images_obj, torch.Tensor) or not isinstance(masks_obj, torch.Tensor):
                    raise TypeError("Expected 'image' and 'mask' batch entries to be torch.Tensor")
                images = images_obj.to(device, non_blocking=True)
                masks = masks_obj.to(device, non_blocking=True)
                with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                    logits = model(images)
                    loss = criterion(logits, masks)
                val_losses.append(float(loss.detach().item()))
                probs = torch.sigmoid(logits).detach().float().cpu().numpy()
                gt_np = masks.detach().float().cpu().numpy()
                val_dices.append(compute_dice(probs[0, 0] >= cfg.threshold, gt_np[0, 0] > 0.5))

        current_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step()
        elapsed = time.perf_counter() - t0

        epoch_row: dict[str, float | int] = {
            "epoch": epoch,
            "train_loss": float(np.mean(train_losses)),
            "train_dice": float(np.mean(train_dices)),
            "val_loss": float(np.mean(val_losses)),
            "val_dice": float(np.mean(val_dices)),
            "lr": current_lr,
            "epoch_sec": round(elapsed, 4),
        }
        history.append(epoch_row)
        print(
            f"[Epoch {epoch:03d}/{cfg.epochs:03d}] "
            f"train_loss={epoch_row['train_loss']:.4f} train_dice={epoch_row['train_dice']:.4f} "
            f"val_loss={epoch_row['val_loss']:.4f} val_dice={epoch_row['val_dice']:.4f} "
            f"lr={current_lr:.2e} ({elapsed:.1f}s)"
        )

        if float(epoch_row["val_dice"]) > best_val_dice:
            best_val_dice = float(epoch_row["val_dice"])
            best_epoch = epoch
            _save_checkpoint(
                best_ckpt_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                epoch=epoch,
                val_dice=float(epoch_row["val_dice"]),
                best_val_dice=best_val_dice,
                best_epoch=best_epoch,
                manifest_sha256=manifest_sha256,
                cfg=cfg,
                cfg_sha256=cfg_sha256,
            )

        _save_checkpoint(
            last_ckpt_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            epoch=epoch,
            val_dice=float(epoch_row["val_dice"]),
            best_val_dice=best_val_dice,
            best_epoch=best_epoch,
            manifest_sha256=manifest_sha256,
            cfg=cfg,
            cfg_sha256=cfg_sha256,
        )

        _write_history_files(
            output_dir=output_dir,
            history=history,
            manifest_sha256=manifest_sha256,
            cfg_sha256=cfg_sha256,
            cfg=cfg,
            device=device,
            use_amp=use_amp,
            best_epoch=best_epoch,
            best_val_dice=best_val_dice,
            best_ckpt_path=best_ckpt_path,
            last_ckpt_path=last_ckpt_path,
            completed=(epoch == cfg.epochs),
        )

    return {
        "branch": "branch_c",
        "smoke_test": cfg.smoke_test,
        "completed": True,
        "manifest_sha256": manifest_sha256,
        "config_sha256": cfg_sha256,
        "device": str(device),
        "amp_active": use_amp,
        "best_epoch": best_epoch,
        "best_val_dice": best_val_dice,
        "best_checkpoint": best_ckpt_path.as_posix(),
        "last_checkpoint": last_ckpt_path.as_posix(),
        "history": history,
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Branch C (4-channel MRI-only ResUNet3D).")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--dice-weight", type=float, default=0.5)
    parser.add_argument("--bce-weight", type=float, default=0.5)
    parser.add_argument("--crop-shape", type=int, nargs=3, default=None, metavar=("D", "H", "W"))
    parser.add_argument("--dropout-p", type=float, default=0.2)
    parser.add_argument("--norm-type", choices=["instance", "group", "batch"], default="instance")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-train-cases", type=int, default=None)
    parser.add_argument("--max-val-cases", type=int, default=None)
    parser.add_argument("--resnet18-weights", type=Path, default=None)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint (.pt) or 'auto' to resume from <output-dir>/last_checkpoint.pt",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.smoke_test:
        epochs = 2 if args.epochs is None else args.epochs
        crop_shape = (64, 64, 64) if args.crop_shape is None else tuple(args.crop_shape)
        max_train = 2 if args.max_train_cases is None else args.max_train_cases
        max_val = 2 if args.max_val_cases is None else args.max_val_cases
        output_dir = DEFAULT_SMOKE_OUTPUT_DIR if args.output_dir is None else args.output_dir
    else:
        epochs = 100 if args.epochs is None else args.epochs
        crop_shape = (128, 128, 128) if args.crop_shape is None else tuple(args.crop_shape)
        max_train = args.max_train_cases
        max_val = args.max_val_cases
        output_dir = DEFAULT_OUTPUT_DIR if args.output_dir is None else args.output_dir

    cfg = BranchCTrainConfig(
        manifest_path=args.manifest.as_posix(),
        output_dir=output_dir.as_posix(),
        seed=args.seed,
        epochs=epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        dice_weight=args.dice_weight,
        bce_weight=args.bce_weight,
        crop_shape=(int(crop_shape[0]), int(crop_shape[1]), int(crop_shape[2])),
        dropout_p=args.dropout_p,
        norm_type=cast(NormType, args.norm_type),
        amp=args.amp,
        device=args.device,
        num_workers=args.num_workers,
        max_train_cases=max_train,
        max_val_cases=max_val,
        resnet18_weights=(args.resnet18_weights.as_posix() if args.resnet18_weights else None),
        smoke_test=args.smoke_test,
        threshold=args.threshold,
        resume=args.resume,
    )
    summary = train_branch_c(cfg)
    best_val_dice = float(cast(float, summary["best_val_dice"]))
    print(
        f"Training complete. Best epoch={summary['best_epoch']} "
        f"best_val_dice={best_val_dice:.4f} "
        f"checkpoint={summary['best_checkpoint']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
