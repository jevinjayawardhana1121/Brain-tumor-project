"""Reproducibility utilities: seed locking, config hashing, and safe artifact IO."""

from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
from pathlib import Path
from typing import Mapping

import numpy as np


def assert_not_under_raw_data(path: Path, raw_root: Path = Path("data/raw")) -> None:
    """Raise ``ValueError`` if ``path`` resolves inside read-only ``data/raw/``."""
    resolved = path.resolve()
    raw_resolved = raw_root.resolve()
    if resolved == raw_resolved or raw_resolved in resolved.parents:
        raise ValueError(f"Refusing to write inside read-only data/raw/: {path}")


def seed_everything(seed: int = 42, *, deterministic: bool = True) -> None:
    """Lock Python, NumPy, and PyTorch RNG seeds for reproducible experiments."""
    os.environ["PYTHONHASHSEED"] = str(int(seed))
    random.seed(int(seed))
    np.random.seed(int(seed))

    try:
        import torch
    except ImportError:
        return

    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    if deterministic and hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def hash_config(config: Mapping[str, object]) -> str:
    """Compute canonical SHA-256 hex digest of a JSON-serializable configuration dict."""
    canonical = json.dumps(
        config,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def sha256_file(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Compute streaming SHA-256 hex digest of a file on disk."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: Mapping[str, object]) -> Path:
    """Write deterministic formatted JSON to ``path`` (refusing ``data/raw/``)."""
    assert_not_under_raw_data(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    path.write_text(text, encoding="utf-8")
    return path


def get_git_info(repo_root: Path = Path(".")) -> dict[str, object]:
    """Best-effort git commit/status snapshot without failing on uncommitted repos."""
    info: dict[str, object] = {"commit": None, "dirty": None}
    try:
        rev = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if rev.returncode == 0:
            info["commit"] = rev.stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if status.returncode == 0:
            info["dirty"] = bool(status.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    return info
