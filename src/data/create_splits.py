"""Deterministic stratified 220 / 55 / 94 split generator for BraTS 2020 + TextBraTS.

Generates ``configs/splits.json`` with an isolated ``random.Random(seed)`` instance
(default seed: 42), stratified by tumor grade (``HGG`` vs. ``LGG``) from
``name_mapping.csv`` via largest-remainder apportionment, with deterministic
unstratified fallback when ``name_mapping.csv`` is unavailable.

Strictly read-only with respect to ``data/raw/``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Mapping, Sequence

from src.contracts.case_data import VALID_SPLITS, SplitName
from src.data.audit_splits import (
    DEFAULT_EXPECTED_SPLIT_COUNTS,
    compute_payload_sha256,
    validate_zero_leakage,
)

DEFAULT_SEED = 42
DEFAULT_OUTPUT_PATH = Path("configs/splits.json")
SCHEMA_VERSION = "1.0.0"


def discover_case_ids(brats_dir: Path) -> list[str]:
    """Return sorted BraTS training case directory names under ``brats_dir``."""
    if not brats_dir.is_dir():
        raise FileNotFoundError(f"BraTS directory does not exist: {brats_dir}")
    case_ids = sorted(
        p.name for p in brats_dir.iterdir() if p.is_dir() and p.name.startswith("BraTS20_Training_")
    )
    if not case_ids:
        raise ValueError(f"No BraTS20_Training_* case directories found in {brats_dir}")
    return case_ids


def load_grade_mapping(name_mapping_csv: Path) -> dict[str, str]:
    """Load ``BraTS_2020_subject_ID -> Grade`` from BraTS 2020 ``name_mapping.csv``."""
    if not name_mapping_csv.is_file():
        raise FileNotFoundError(f"name_mapping.csv not found: {name_mapping_csv}")

    mapping: dict[str, str] = {}
    with name_mapping_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"Empty CSV header in {name_mapping_csv}")
        required = {"BraTS_2020_subject_ID", "Grade"}
        missing = required - set(reader.fieldnames)
        if missing:
            raise ValueError(
                f"name_mapping.csv missing required columns {sorted(missing)}: {reader.fieldnames}"
            )
        for row in reader:
            cid = row["BraTS_2020_subject_ID"].strip()
            grade = row["Grade"].strip()
            if not cid or not grade:
                raise ValueError(f"Blank ID or Grade row in {name_mapping_csv}: {row!r}")
            if cid in mapping:
                raise ValueError(f"Duplicate BraTS_2020_subject_ID in {name_mapping_csv}: {cid!r}")
            mapping[cid] = grade
    return mapping


def _largest_remainder_ints(total: int, weights: Mapping[str, float]) -> dict[str, int]:
    """Apportion ``total`` integers proportionally to ``weights`` via Hamilton's method."""
    weight_sum = sum(weights.values())
    if weight_sum <= 0.0:
        raise ValueError("weights sum must be > 0")
    quotas = {k: total * (w / weight_sum) for k, w in weights.items()}
    floors = {k: int(q) for k, q in quotas.items()}
    remainder = total - sum(floors.values())
    # Deterministic tie-break: largest fractional remainder, then ascending key name.
    ranked = sorted(
        weights.keys(),
        key=lambda k: (-(quotas[k] - floors[k]), k),
    )
    for k in ranked[:remainder]:
        floors[k] += 1
    return floors


def allocate_stratified_counts(
    group_sizes: Mapping[str, int],
    split_targets: Mapping[SplitName, int],
) -> dict[str, dict[SplitName, int]]:
    """Compute exact per-(grade, split) counts matching both row and column totals.

    Applies largest-remainder apportionment across splits per group while preserving
    exact ``split_targets`` sums and exact ``group_sizes`` sums.
    """
    total_cases = sum(group_sizes.values())
    total_target = sum(split_targets.values())
    if total_cases != total_target:
        raise ValueError(
            f"Total cases ({total_cases}) does not equal sum of split targets ({total_target})"
        )

    groups_sorted = sorted(group_sizes.keys())
    # Initial proportional quotas for every (group, split) cell.
    quotas: dict[tuple[str, SplitName], float] = {
        (g, s): (group_sizes[g] * split_targets[s]) / float(total_cases)
        for g in groups_sorted
        for s in VALID_SPLITS
    }
    alloc: dict[str, dict[SplitName, int]] = {
        g: {s: int(quotas[(g, s)]) for s in VALID_SPLITS} for g in groups_sorted
    }

    # First reconcile row totals for every group via Hamilton largest remainders.
    for g in groups_sorted:
        rem = group_sizes[g] - sum(alloc[g].values())
        ranked_splits = sorted(
            VALID_SPLITS,
            key=lambda s: (-(quotas[(g, s)] - alloc[g][s]), s),
        )
        for s in ranked_splits[:rem]:
            alloc[g][s] += 1

    # Then reconcile any residual column-sum discrepancy against split_targets
    # by moving 1 unit from an over-allocated split to an under-allocated split
    # in the group with the most favorable fractional remainder delta.
    while True:
        col_diff = {
            s: sum(alloc[g][s] for g in groups_sorted) - split_targets[s]
            for s in VALID_SPLITS
        }
        over = [s for s in VALID_SPLITS if col_diff[s] > 0]
        under = [s for s in VALID_SPLITS if col_diff[s] < 0]
        if not over and not under:
            break
        best_move: tuple[float, str, SplitName, SplitName] | None = None
        for s_from in over:
            for s_to in under:
                for g in groups_sorted:
                    if alloc[g][s_from] <= 0:
                        continue
                    # Prefer removing where cell was rounded up most and adding where rounded down most.
                    gain = (
                        (quotas[(g, s_to)] - alloc[g][s_to])
                        - (quotas[(g, s_from)] - alloc[g][s_from])
                    )
                    candidate = (gain, g, s_from, s_to)
                    if best_move is None or candidate[0] > best_move[0]:
                        best_move = candidate
        if best_move is None:
            raise AssertionError("Failed to reconcile stratified split allocation")
        _gain, g_pick, s_from, s_to = best_move
        alloc[g_pick][s_from] -= 1
        alloc[g_pick][s_to] += 1

    return alloc


def generate_splits(
    case_ids: Sequence[str],
    *,
    seed: int = DEFAULT_SEED,
    split_counts: Mapping[SplitName, int] | None = None,
    name_mapping_csv: Path | None = None,
) -> dict[str, object]:
    """Generate a deterministic, zero-leakage split payload dictionary."""
    target_counts: dict[SplitName, int] = dict(
        DEFAULT_EXPECTED_SPLIT_COUNTS if split_counts is None else split_counts
    )
    unique_ids = sorted(set(cid.strip() for cid in case_ids))
    if len(unique_ids) != len(case_ids):
        raise ValueError("Input case_ids contains duplicates")
    if len(unique_ids) != sum(target_counts.values()):
        raise ValueError(
            f"Expected {sum(target_counts.values())} unique case IDs, got {len(unique_ids)}"
        )

    rng = random.Random(seed)
    source_mapping_path: str | None = None
    source_mapping_sha256: str | None = None
    grade_by_id: dict[str, str] | None = None
    stratified_by: str | None = None
    warnings: list[str] = []

    if name_mapping_csv is not None and name_mapping_csv.is_file():
        loaded_grades = load_grade_mapping(name_mapping_csv)
        missing_in_map = sorted(set(unique_ids) - set(loaded_grades.keys()))
        if missing_in_map:
            warnings.append(
                f"Fallback to unstratified split: {len(missing_in_map)} case IDs missing "
                f"from {name_mapping_csv.as_posix()}"
            )
        else:
            grade_by_id = {cid: loaded_grades[cid] for cid in unique_ids}
            stratified_by = "Grade"
            source_mapping_path = name_mapping_csv.as_posix()
            source_mapping_sha256 = hashlib.sha256(
                name_mapping_csv.read_bytes()
            ).hexdigest()
    elif name_mapping_csv is not None:
        warnings.append(
            f"Fallback to unstratified split: name_mapping.csv not found at "
            f"{name_mapping_csv.as_posix()}"
        )
    else:
        warnings.append("No name_mapping.csv provided; using deterministic unstratified split")

    raw_splits: dict[SplitName, list[str]] = {s: [] for s in VALID_SPLITS}
    grade_counts_by_split: dict[str, dict[str, int]] = {s: {} for s in VALID_SPLITS}

    if grade_by_id is not None:
        by_grade: dict[str, list[str]] = {}
        for cid in unique_ids:
            by_grade.setdefault(grade_by_id[cid], []).append(cid)
        group_sizes = {g: len(ids) for g, ids in sorted(by_grade.items())}
        alloc = allocate_stratified_counts(group_sizes, target_counts)

        for grade in sorted(by_grade.keys()):
            pool = list(by_grade[grade])
            rng.shuffle(pool)
            cursor = 0
            for split in VALID_SPLITS:
                take = alloc[grade][split]
                raw_splits[split].extend(pool[cursor : cursor + take])
                grade_counts_by_split[split][grade] = take
                cursor += take
            assert cursor == len(pool)
    else:
        pool = list(unique_ids)
        rng.shuffle(pool)
        cursor = 0
        for split in VALID_SPLITS:
            take = target_counts[split]
            raw_splits[split].extend(pool[cursor : cursor + take])
            cursor += take
        assert cursor == len(pool)

    validated = validate_zero_leakage(raw_splits, expected_counts=target_counts)
    splits_obj: dict[str, list[str]] = {s: list(validated[s]) for s in VALID_SPLITS}
    splits_sha256 = compute_payload_sha256(splits_obj)

    overall_grades = (
        dict(sorted(Counter(grade_by_id.values()).items())) if grade_by_id is not None else {}
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "seed": int(seed),
        "stratified_by": stratified_by,
        "split_counts": {s: int(target_counts[s]) for s in VALID_SPLITS},
        "total_cases": len(unique_ids),
        "overall_grade_counts": overall_grades,
        "grade_counts_by_split": grade_counts_by_split,
        "source_name_mapping_csv": source_mapping_path,
        "source_name_mapping_sha256": source_mapping_sha256,
        "warnings": warnings,
        "splits_sha256": splits_sha256,
        "splits": splits_obj,
    }


def write_splits_json(payload: Mapping[str, object], output_path: Path) -> Path:
    """Write deterministic formatted JSON split config to ``output_path``."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    output_path.write_text(text, encoding="utf-8")
    return output_path


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate deterministic stratified 220/55/94 splits for BraTS 2020."
    )
    parser.add_argument("--brats-dir", type=Path, required=True)
    parser.add_argument("--name-mapping-csv", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--train-count", type=int, default=DEFAULT_EXPECTED_SPLIT_COUNTS["train"])
    parser.add_argument("--val-count", type=int, default=DEFAULT_EXPECTED_SPLIT_COUNTS["val"])
    parser.add_argument("--test-count", type=int, default=DEFAULT_EXPECTED_SPLIT_COUNTS["test"])
    parser.add_argument("--output-path", type=Path, default=DEFAULT_OUTPUT_PATH)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    case_ids = discover_case_ids(args.brats_dir)
    name_mapping = args.name_mapping_csv
    if name_mapping is None:
        auto_csv = args.brats_dir / "name_mapping.csv"
        if auto_csv.is_file():
            name_mapping = auto_csv

    split_counts: dict[SplitName, int] = {
        "train": args.train_count,
        "val": args.val_count,
        "test": args.test_count,
    }
    payload = generate_splits(
        case_ids=case_ids,
        seed=args.seed,
        split_counts=split_counts,
        name_mapping_csv=name_mapping,
    )
    out = write_splits_json(payload, args.output_path)
    print(f"Wrote splits: {out.as_posix()} (splits_sha256={payload['splits_sha256']})")
    print(f"Seed={payload['seed']}, stratified_by={payload['stratified_by']}")
    print(f"Split counts: {payload['split_counts']}")
    print(f"Grade counts by split: {json.dumps(payload['grade_counts_by_split'], sort_keys=True)}")
    for warning in payload["warnings"]:  # type: ignore[union-attr]
        print(f"WARNING: {warning}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
