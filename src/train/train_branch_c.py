"""Phase 3: Branch C (4-channel MRI-only baseline) training loop.

Uses ``ResUNet3D(in_channels=4, out_channels=1)``, combined ``Dice + BCEWithLogitsLoss``,
``AdamW``, fixed random seed (default ``42``), SHA-256 manifest verification, and
best-validation-Dice checkpointing. Keeps ``data/raw/`` strictly read-only.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from src.data.brats_dataset import (
    BRANCH_C_CHANNEL_ORDER,
    DEFAULT_MANIFEST_PATH,
    BraTSManifestDataset,
    collate_case_batch,
)
from src.eval.metrics import compute_dice
from src.models.i3d_inflation import inflate_resnet18_encoder_into_unet3d
from src.models.unet3d import ResUNet3D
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
    norm_type: str = "instance"
    amp: bool = False
    device: str = "auto"
    num_workers: int = 0
    max_train_cases: int | None = None
    max_val_cases: int | None = None
    resnet18_weights: str | None = None
    smoke_test: bool = False
    threshold: float = 0.5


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


def _save_checkpoint(
    path: Path,
    *,
    model: ResUNet3D,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    val_dice: float,
    manifest_sha256: str,
    cfg: BranchCTrainConfig,
    cfg_sha256: str,
) -> None:
    assert_not_under_raw_data(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "branch": "branch_c",
            "epoch": int(epoch),
            "val_dice": float(val_dice),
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
        },
        path,
    )


def train_branch_c(cfg: BranchCTrainConfig) -> dict[str, object]:
    """Run reproducible Branch C training and return the final run summary dict."""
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

    gen = torch.Generator().manual_seed(cfg.seed)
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

    model = ResUNet3D(
        in_channels=4,
        out_channels=1,
        norm_type=cfg.norm_type,  # type: ignore[arg-type]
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

    cfg_dict = asdict(cfg)
    cfg_sha256 = hash_config(cfg_dict)
    run_meta: dict[str, object] = {
        "branch": "branch_c",
        "channel_order": list(BRANCH_C_CHANNEL_ORDER),
        "config": cfg_dict,
        "config_sha256": cfg_sha256,
        "manifest_sha256": manifest_sha256,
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

    history: list[dict[str, float | int]] = []
    best_val_dice = -1.0
    best_epoch = -1
    best_ckpt_path = output_dir / "best_checkpoint.pt"
    last_ckpt_path = output_dir / "last_checkpoint.pt"

    for epoch in range(1, cfg.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        train_losses: list[float] = []
        train_dices: list[float] = []

        for batch in train_loader:
            images = batch["image"].to(device, non_blocking=True)  # type: ignore[union-attr]
            masks = batch["mask"].to(device, non_blocking=True)  # type: ignore[union-attr]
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
                probs = torch.sigmoid(logits).detach().cpu().numpy()
                gt_np = masks.detach().cpu().numpy()
                for b_idx in range(probs.shape[0]):
                    train_dices.append(
                        compute_dice(probs[b_idx, 0] >= cfg.threshold, gt_np[b_idx, 0] > 0.5)
                    )

        model.eval()
        val_losses: list[float] = []
        val_dices: list[float] = []
        with torch.no_grad():
            for batch in val_loader:
                images = batch["image"].to(device, non_blocking=True)  # type: ignore[union-attr]
                masks = batch["mask"].to(device, non_blocking=True)  # type: ignore[union-attr]
                with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                    logits = model(images)
                    loss = criterion(logits, masks)
                val_losses.append(float(loss.detach().item()))
                probs = torch.sigmoid(logits).detach().cpu().numpy()
                gt_np = masks.detach().cpu().numpy()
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

        if epoch_row["val_dice"] > best_val_dice:
            best_val_dice = float(epoch_row["val_dice"])
            best_epoch = epoch
            _save_checkpoint(
                best_ckpt_path,
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                val_dice=best_val_dice,
                manifest_sha256=manifest_sha256,
                cfg=cfg,
                cfg_sha256=cfg_sha256,
            )

        _save_checkpoint(
            last_ckpt_path,
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            val_dice=float(epoch_row["val_dice"]),
            manifest_sha256=manifest_sha256,
            cfg=cfg,
            cfg_sha256=cfg_sha256,
        )

    csv_path = output_dir / "metrics_history.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    summary: dict[str, object] = {
        "branch": "branch_c",
        "smoke_test": cfg.smoke_test,
        "manifest_sha256": manifest_sha256,
        "config_sha256": cfg_sha256,
        "device": str(device),
        "amp_active": use_amp,
        "best_epoch": best_epoch,
        "best_val_dice": best_val_dice,
        "best_checkpoint": best_ckpt_path.as_posix(),
        "last_checkpoint": last_ckpt_path.as_posix(),
        "history": history,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_json(output_dir / "metrics_history.json", summary)
    return summary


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
        norm_type=args.norm_type,
        amp=args.amp,
        device=args.device,
        num_workers=args.num_workers,
        max_train_cases=max_train,
        max_val_cases=max_val,
        resnet18_weights=(args.resnet18_weights.as_posix() if args.resnet18_weights else None),
        smoke_test=args.smoke_test,
        threshold=args.threshold,
    )
    summary = train_branch_c(cfg)
    print(
        f"Training complete. Best epoch={summary['best_epoch']} "
        f"best_val_dice={summary['best_val_dice']:.4f} "
        f"checkpoint={summary['best_checkpoint']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
