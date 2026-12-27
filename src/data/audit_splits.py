"""Split leakage verification, dataset completeness audit, and SHA-256 manifest locking.

Strictly read-only with respect to ``data/raw/``. Writes audit artifacts
(``locked_split_manifest.json`` and ``data_audit_log.csv``) only to the
requested output directory (default: ``artifacts/week8``).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Sequence

from src.contracts.case_data import (
    ALL_MRI_MODALITIES,
    REQUIRED_MRI_INPUT_MODALITIES,
    VALID_SPLITS,
    BranchEligibility,
    LateralityLabel,
    ModalityPaths,
    ReportMetadata,
    SplitName,
    compute_branch_eligibility,
)

SCHEMA_VERSION = "1.0.0"
DEFAULT_EXPECTED_SPLIT_COUNTS: dict[SplitName, int] = {
    "train": 220,
    "val": 55,
    "test": 94,
}
DEFAULT_OUTPUT_DIR = Path("artifacts/week8")
MANIFEST_FILENAME = "locked_split_manifest.json"
AUDIT_CSV_FILENAME = "data_audit_log.csv"

_NIFTI_EXTENSIONS: tuple[str, ...] = (".nii.gz", ".nii")

# Documented upstream BraTS 2020 filename anomalies resolved strictly read-only
# without renaming or modifying files inside data/raw/.
KNOWN_MODALITY_ALIASES: dict[tuple[str, str], tuple[str, ...]] = {
    ("BraTS20_Training_355", "seg"): ("W39_1998.09.19_Segm.nii",),
}
_REPORT_JSON_TEXT_KEYS: tuple[str, ...] = (
    "report",
    "text",
    "description",
    "findings",
    "impression",
    "content",
)
_PLACEHOLDER_REPORTS: frozenset[str] = frozenset(
    {
        "n/a",
        "na",
        "none",
        "null",
        "nil",
        "missing",
        "unavailable",
        "unreadable",
        "empty",
        "unknown",
        "error",
        "corrupt",
        "corrupted",
        "tbd",
        "todo",
        "-",
        "--",
    }
)

_LOCATION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("frontoparietal", re.compile(r"\bfronto[\s-]?parietal\b", re.IGNORECASE)),
    ("frontotemporal", re.compile(r"\bfronto[\s-]?temporal\b", re.IGNORECASE)),
    ("temporoparietal", re.compile(r"\btemporo[\s-]?parietal\b", re.IGNORECASE)),
    ("parietooccipital", re.compile(r"\bparieto[\s-]?occipital\b", re.IGNORECASE)),
    ("frontal", re.compile(r"\bfrontal\b", re.IGNORECASE)),
    ("parietal", re.compile(r"\bparietal\b", re.IGNORECASE)),
    ("temporal", re.compile(r"\btemporal\b", re.IGNORECASE)),
    ("occipital", re.compile(r"\boccipital\b", re.IGNORECASE)),
    ("basal ganglia", re.compile(r"\bbasal\s+ganglia\b", re.IGNORECASE)),
    ("thalamus", re.compile(r"\bthalam(?:us|ic)\b", re.IGNORECASE)),
    ("insula", re.compile(r"\binsul(?:a|ar)\b", re.IGNORECASE)),
    ("cerebellum", re.compile(r"\bcerebell(?:um|ar)\b", re.IGNORECASE)),
    ("brainstem", re.compile(r"\bbrain\s?stem\b", re.IGNORECASE)),
    ("pons", re.compile(r"\bpons\b|\bpontine\b", re.IGNORECASE)),
    ("midbrain", re.compile(r"\bmidbrain\b", re.IGNORECASE)),
    ("periventricular", re.compile(r"\bperiventricular\b", re.IGNORECASE)),
    ("ventricle", re.compile(r"\bventric(?:le|ular)\b", re.IGNORECASE)),
    ("corpus callosum", re.compile(r"\bcorpus\s+callosum\b", re.IGNORECASE)),
    ("subcortical", re.compile(r"\bsubcortical\b", re.IGNORECASE)),
    ("deep white matter", re.compile(r"\bdeep\s+white\s+matter\b", re.IGNORECASE)),
    ("centrum semiovale", re.compile(r"\bcentrum\s+semiovale\b", re.IGNORECASE)),
    ("corona radiata", re.compile(r"\bcorona\s+radiata\b", re.IGNORECASE)),
    ("internal capsule", re.compile(r"\binternal\s+capsule\b", re.IGNORECASE)),
    ("external capsule", re.compile(r"\bexternal\s+capsule\b", re.IGNORECASE)),
    ("hippocampus", re.compile(r"\bhippocamp(?:us|al)\b", re.IGNORECASE)),
    ("cingulate", re.compile(r"\bcingulate\b", re.IGNORECASE)),
    ("sylvian", re.compile(r"\bsylvian\b", re.IGNORECASE)),
)

_SIZE_DIM_PATTERN = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:[x×]\s*\d+(?:\.\d+)?){0,2}\s*(?:cm|mm)\b",
    re.IGNORECASE,
)
_SIZE_QUAL_PATTERN = re.compile(
    r"\b(?:tiny|small|moderate|moderately[\s-]sized|large|bulky|extensive|focal|multifocal|diffuse|huge|massive)\b",
    re.IGNORECASE,
)
_LEFT_PATTERN = re.compile(r"\bleft\b", re.IGNORECASE)
_RIGHT_PATTERN = re.compile(r"\bright\b", re.IGNORECASE)
_BILATERAL_PATTERN = re.compile(r"\bbilateral(?:ly)?\b", re.IGNORECASE)
_MIDLINE_PATTERN = re.compile(r"\b(?:midline|central|centrally)\b", re.IGNORECASE)
_VENTRICULAR_COMPRESSION_SENTENCE = re.compile(
    r"[^.]*\bventricular\s+compression\b[^.]*\.?", re.IGNORECASE
)

AUDIT_CSV_COLUMNS: tuple[str, ...] = (
    "case_id",
    "split",
    "has_t1",
    "has_t1ce",
    "has_t2",
    "has_flair",
    "has_seg",
    "mri_complete",
    "report_available",
    "report_parseable",
    "report_laterality",
    "report_location_cues",
    "report_size_cues",
    "report_parse_error",
    "branch_a_eligible",
    "branch_b_eligible",
    "branch_c_eligible",
    "exclusion_reasons",
    "t1_path",
    "t1ce_path",
    "t2_path",
    "flair_path",
    "seg_path",
    "alias_used",
    "report_path",
)


class DataLeakageError(ValueError):
    """Raised when duplicate or cross-split overlapping case IDs are detected."""


@dataclass(frozen=True, slots=True)
class CaseAuditRecord:
    """Immutable per-case completeness and branch-eligibility audit entry."""

    case_id: str
    split: SplitName
    modalities: ModalityPaths
    modality_exists: dict[str, bool]
    modality_sizes_bytes: dict[str, int | None]
    report: ReportMetadata
    eligibility: BranchEligibility
    modality_aliases: dict[str, str | None] = field(default_factory=dict)

    @property
    def mri_complete(self) -> bool:
        """True iff all 4 MRI inputs and ground-truth seg exist and are non-empty."""
        return all(bool(self.modality_exists.get(m, False)) for m in ALL_MRI_MODALITIES)

    @property
    def alias_used(self) -> str | None:
        """Return semicolon-joined alias filename(s) used for this case, or ``None``."""
        used = [
            alias
            for m in ALL_MRI_MODALITIES
            if (alias := self.modality_aliases.get(m)) is not None
        ]
        return ";".join(used) if used else None

    def to_manifest_dict(self) -> dict[str, object]:
        """Convert to a deterministic JSON-serializable manifest dictionary."""
        return {
            "case_id": self.case_id,
            "split": self.split,
            "mri_complete": self.mri_complete,
            "alias_used": self.alias_used,
            "modality_paths": self.modalities.as_str_dict(),
            "modality_aliases": {
                m: self.modality_aliases.get(m) for m in ALL_MRI_MODALITIES
            },
            "modality_exists": {m: bool(self.modality_exists.get(m, False)) for m in ALL_MRI_MODALITIES},
            "modality_sizes_bytes": {
                m: self.modality_sizes_bytes.get(m) for m in ALL_MRI_MODALITIES
            },
            "report": self.report.to_dict(),
            "eligibility": self.eligibility.to_dict(),
        }

    def to_csv_row(self) -> dict[str, str | bool]:
        """Convert to a flat dictionary matching ``AUDIT_CSV_COLUMNS``."""
        paths = self.modalities.as_str_dict()
        return {
            "case_id": self.case_id,
            "split": self.split,
            "has_t1": bool(self.modality_exists.get("t1", False)),
            "has_t1ce": bool(self.modality_exists.get("t1ce", False)),
            "has_t2": bool(self.modality_exists.get("t2", False)),
            "has_flair": bool(self.modality_exists.get("flair", False)),
            "has_seg": bool(self.modality_exists.get("seg", False)),
            "mri_complete": self.mri_complete,
            "report_available": self.report.available,
            "report_parseable": self.report.parseable,
            "report_laterality": self.report.laterality or "",
            "report_location_cues": ";".join(self.report.location_cues),
            "report_size_cues": ";".join(self.report.size_cues),
            "report_parse_error": self.report.parse_error or "",
            "branch_a_eligible": self.eligibility.branch_a,
            "branch_b_eligible": self.eligibility.branch_b,
            "branch_c_eligible": self.eligibility.branch_c,
            "exclusion_reasons": ";".join(self.eligibility.exclusion_reasons),
            "t1_path": paths["t1"] or "",
            "t1ce_path": paths["t1ce"] or "",
            "t2_path": paths["t2"] or "",
            "flair_path": paths["flair"] or "",
            "seg_path": paths["seg"] or "",
            "alias_used": self.alias_used or "",
            "report_path": self.report.report_path.as_posix() if self.report.report_path else "",
        }


def _validate_case_id_token(case_id: str, split_name: str) -> str:
    if not isinstance(case_id, str):
        raise TypeError(
            f"Split {split_name!r} contains non-string case ID: {case_id!r}"
        )
    cleaned = case_id.strip()
    if not cleaned:
        raise ValueError(f"Split {split_name!r} contains an empty/whitespace case ID")
    if any(sep in cleaned for sep in ("/", "\\")):
        raise ValueError(
            f"Split {split_name!r} contains invalid case ID with path separator: {cleaned!r}"
        )
    return cleaned


def load_split_ids(split_path: Path) -> list[str]:
    """Load case IDs from a ``.txt`` (one ID per line) or ``.json`` (list) file.

    Preserves duplicates intentionally so ``validate_zero_leakage()`` catches them.
    """
    if not split_path.is_file():
        raise FileNotFoundError(f"Split file does not exist: {split_path}")

    suffix = split_path.suffix.lower()
    if suffix == ".json":
        raw = json.loads(split_path.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            raise ValueError(
                f"Expected JSON array of case IDs in {split_path}, got {type(raw).__name__}"
            )
        return [_validate_case_id_token(item, split_path.name) for item in raw]

    ids: list[str] = []
    for line in split_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        ids.append(_validate_case_id_token(stripped, split_path.name))
    return ids


def load_splits_from_json(splits_json_path: Path) -> dict[SplitName, list[str]]:
    """Load train/val/test case ID lists from a plain or enriched splits JSON file."""
    if not splits_json_path.is_file():
        raise FileNotFoundError(f"Splits JSON does not exist: {splits_json_path}")

    raw = json.loads(splits_json_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(
            f"Expected JSON object mapping split names to ID lists in {splits_json_path}"
        )

    split_block = raw["splits"] if "splits" in raw else raw
    if not isinstance(split_block, dict):
        raise ValueError(
            f"Expected 'splits' entry in {splits_json_path} to be a JSON object"
        )

    missing_keys = [s for s in VALID_SPLITS if s not in split_block]
    extra_keys = sorted(set(split_block.keys()) - set(VALID_SPLITS))
    if missing_keys or extra_keys:
        raise ValueError(
            f"Splits JSON keys must be exactly {VALID_SPLITS}; "
            f"missing={missing_keys}, extra={extra_keys}"
        )

    result: dict[SplitName, list[str]] = {}
    for split in VALID_SPLITS:
        entries = split_block[split]
        if not isinstance(entries, list):
            raise ValueError(
                f"Split {split!r} in {splits_json_path} must be a list, "
                f"got {type(entries).__name__}"
            )
        result[split] = [_validate_case_id_token(item, split) for item in entries]
    return result


def validate_zero_leakage(
    splits: Mapping[SplitName, Sequence[str]],
    expected_counts: Mapping[SplitName, int] | None = None,
) -> dict[SplitName, tuple[str, ...]]:
    """Validate split keys, exact counts, intra-split uniqueness, and zero cross-split overlap.

    Raises ``DataLeakageError`` on any duplicate or cross-split case ID overlap
    (including case-insensitive collisions).
    """
    missing_splits = [s for s in VALID_SPLITS if s not in splits]
    extra_splits = sorted(set(splits.keys()) - set(VALID_SPLITS))
    if missing_splits or extra_splits:
        raise ValueError(
            f"splits must contain exact keys {VALID_SPLITS}; "
            f"missing={missing_splits}, extra={extra_splits}"
        )

    cleaned_lists: dict[SplitName, list[str]] = {
        split: [_validate_case_id_token(cid, split) for cid in splits[split]]
        for split in VALID_SPLITS
    }

    # 1. Check duplicates within each split (exact and case-insensitive).
    intra_dups: dict[str, list[str]] = {}
    for split in VALID_SPLITS:
        exact_counts = Counter(cleaned_lists[split])
        dups = sorted(cid for cid, count in exact_counts.items() if count > 1)
        if dups:
            intra_dups[split] = dups
    if intra_dups:
        raise DataLeakageError(
            f"Intra-split duplicate case IDs detected: {intra_dups}"
        )

    # 2. Check cross-split overlaps (exact).
    split_sets: dict[SplitName, set[str]] = {
        split: set(cleaned_lists[split]) for split in VALID_SPLITS
    }
    overlaps: dict[str, list[str]] = {}
    pairs: tuple[tuple[SplitName, SplitName], ...] = (
        ("train", "val"),
        ("train", "test"),
        ("val", "test"),
    )
    for left, right in pairs:
        shared = sorted(split_sets[left] & split_sets[right])
        if shared:
            overlaps[f"{left}&{right}"] = shared
    if overlaps:
        raise DataLeakageError(
            f"Cross-split case ID leakage detected: {overlaps}"
        )

    # 3. Check case-insensitive collisions across ALL cases.
    folded_to_originals: dict[str, list[tuple[str, str]]] = {}
    for split in VALID_SPLITS:
        for cid in cleaned_lists[split]:
            folded_to_originals.setdefault(cid.casefold(), []).append((split, cid))
    collisions = {
        key: vals for key, vals in sorted(folded_to_originals.items()) if len(vals) > 1
    }
    if collisions:
        raise DataLeakageError(
            f"Case-insensitive case ID collisions detected: {collisions}"
        )

    # 4. Enforce split sizes if expected_counts provided.
    target_counts = (
        DEFAULT_EXPECTED_SPLIT_COUNTS if expected_counts is None else expected_counts
    )
    mismatches: dict[str, dict[str, int]] = {}
    for split in VALID_SPLITS:
        if split not in target_counts:
            raise ValueError(f"expected_counts missing split key {split!r}")
        expected = int(target_counts[split])
        actual = len(cleaned_lists[split])
        if actual != expected:
            mismatches[split] = {"expected": expected, "actual": actual}
    if mismatches:
        raise ValueError(f"Split count mismatch: {mismatches}")

    return {split: tuple(sorted(cleaned_lists[split])) for split in VALID_SPLITS}


def parse_radiology_report(
    text: str,
    *,
    report_path: Path | None = None,
) -> ReportMetadata:
    """Deterministically parse spatial, laterality, and size cues from report text.

    A report is marked ``parseable=True`` only if it is valid non-placeholder text
    containing at least one extractable laterality or anatomical location cue
    required to anchor the Branch A/B 3D Gaussian spatial prior.
    """
    if not isinstance(text, str):
        return ReportMetadata(
            report_path=report_path,
            available=True,
            parseable=False,
            parse_error=f"non_string_report_content:{type(text).__name__}",
        )

    cleaned = text.strip()
    if not cleaned:
        return ReportMetadata(
            report_path=report_path,
            available=True,
            parseable=False,
            parse_error="empty_report",
        )

    if cleaned.casefold() in _PLACEHOLDER_REPORTS:
        return ReportMetadata(
            report_path=report_path,
            available=True,
            parseable=False,
            parse_error="placeholder_report_text",
        )

    # Reject binary/control-character corruption (excluding standard whitespace).
    control_chars = sum(
        1 for ch in cleaned if ord(ch) < 32 and ch not in ("\n", "\r", "\t")
    )
    if control_chars > 0:
        return ReportMetadata(
            report_path=report_path,
            available=True,
            parseable=False,
            parse_error="contains_control_characters",
        )

    # Exclude secondary "ventricular compression" sentences so contralateral
    # ventricle mass-effect notes do not flip lesion laterality to "bilateral",
    # and negated boilerplate ("Ventricular compression is not observed.") does
    # not falsely mark a cue-less report as parseable.
    cue_text = _VENTRICULAR_COMPRESSION_SENTENCE.sub(" ", cleaned).strip()

    has_bilateral = bool(_BILATERAL_PATTERN.search(cue_text))
    has_left = bool(_LEFT_PATTERN.search(cue_text))
    has_right = bool(_RIGHT_PATTERN.search(cue_text))
    has_midline = bool(_MIDLINE_PATTERN.search(cue_text))

    laterality: LateralityLabel | None
    if has_bilateral or (has_left and has_right):
        laterality = "bilateral"
    elif has_left:
        laterality = "left"
    elif has_right:
        laterality = "right"
    elif has_midline:
        laterality = "midline"
    else:
        laterality = None

    locations = tuple(
        label for label, pattern in _LOCATION_PATTERNS if pattern.search(cue_text)
    )

    dim_matches = [m.group(0).strip().lower() for m in _SIZE_DIM_PATTERN.finditer(cue_text)]
    qual_matches = [m.group(0).strip().lower() for m in _SIZE_QUAL_PATTERN.finditer(cue_text)]
    # Preserve order while deduplicating.
    size_cues = tuple(dict.fromkeys([*dim_matches, *qual_matches]))

    if laterality is None and not locations:
        return ReportMetadata(
            report_path=report_path,
            available=True,
            parseable=False,
            laterality=None,
            location_cues=(),
            size_cues=size_cues,
            parse_error="no_spatial_or_laterality_cues",
        )

    return ReportMetadata(
        report_path=report_path,
        available=True,
        parseable=True,
        laterality=laterality,
        location_cues=locations,
        size_cues=size_cues,
        parse_error=None,
    )


def _find_modality_file(
    case_dir: Path, case_id: str, modality: str
) -> tuple[Path | None, bool, int | None, str | None]:
    """Locate a single BraTS modality NIfTI file (read-only) with audited alias fallback.

    Returns ``(path, exists_and_nonempty, size_bytes, alias_used)``.
    """
    matches: list[Path] = []
    for ext in _NIFTI_EXTENSIONS:
        candidate = case_dir / f"{case_id}_{modality}{ext}"
        if candidate.is_file():
            matches.append(candidate)

    if len(matches) > 1:
        raise ValueError(
            f"Ambiguous duplicate NIfTI files for case {case_id!r}, modality {modality!r}: "
            f"{[p.as_posix() for p in matches]}"
        )
    if len(matches) == 1:
        path = matches[0]
        size = int(path.stat().st_size)
        return path, size > 0, size, None

    alias_candidates = KNOWN_MODALITY_ALIASES.get((case_id, modality), ())
    alias_matches: list[tuple[Path, str]] = []
    for alias_name in alias_candidates:
        candidate = case_dir / alias_name
        if candidate.is_file():
            alias_matches.append((candidate, alias_name))

    if len(alias_matches) > 1:
        raise ValueError(
            f"Ambiguous duplicate alias NIfTI files for case {case_id!r}, modality {modality!r}: "
            f"{[p.as_posix() for p, _ in alias_matches]}"
        )
    if len(alias_matches) == 1:
        path, alias_name = alias_matches[0]
        size = int(path.stat().st_size)
        return path, size > 0, size, alias_name

    return None, False, None, None


def _locate_report_file(textbrats_dir: Path | None, case_id: str) -> tuple[Path | None, str | None]:
    """Locate a TextBraTS report file for ``case_id`` (read-only).

    Returns ``(report_path, ambiguity_error)``.
    """
    if textbrats_dir is None or not textbrats_dir.exists():
        return None, None

    candidates = (
        textbrats_dir / f"{case_id}_flair_text.txt",
        textbrats_dir / case_id / f"{case_id}_flair_text.txt",
        textbrats_dir / "TextBraTSData" / case_id / f"{case_id}_flair_text.txt",
        textbrats_dir / f"{case_id}.txt",
        textbrats_dir / case_id / f"{case_id}.txt",
        textbrats_dir / f"{case_id}.json",
        textbrats_dir / case_id / f"{case_id}.json",
    )
    found = [p for p in candidates if p.is_file()]
    if len(found) > 1:
        return found[0], f"ambiguous_multiple_report_files:{len(found)}"
    if len(found) == 1:
        return found[0], None
    return None, None


def load_and_parse_report(textbrats_dir: Path | None, case_id: str) -> ReportMetadata:
    """Read and parse a case's TextBraTS report without silently swallowing errors."""
    report_path, ambiguity_error = _locate_report_file(textbrats_dir, case_id)
    if ambiguity_error is not None:
        return ReportMetadata(
            report_path=report_path,
            available=True,
            parseable=False,
            parse_error=ambiguity_error,
        )
    if report_path is None:
        return ReportMetadata(
            report_path=None,
            available=False,
            parseable=False,
            parse_error="report_file_missing",
        )

    try:
        raw_text = report_path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        return ReportMetadata(
            report_path=report_path,
            available=True,
            parseable=False,
            parse_error=f"unicode_decode_error:{exc.reason}",
        )
    except OSError as exc:
        return ReportMetadata(
            report_path=report_path,
            available=True,
            parseable=False,
            parse_error=f"os_error:{exc.strerror or type(exc).__name__}",
        )

    if report_path.suffix.lower() == ".json":
        try:
            payload = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            return ReportMetadata(
                report_path=report_path,
                available=True,
                parseable=False,
                parse_error=f"invalid_json:{exc.msg}",
            )
        if not isinstance(payload, dict):
            return ReportMetadata(
                report_path=report_path,
                available=True,
                parseable=False,
                parse_error=f"json_root_not_object:{type(payload).__name__}",
            )
        extracted: str | None = None
        for key in _REPORT_JSON_TEXT_KEYS:
            value = payload.get(key)
            if isinstance(value, str):
                extracted = value
                break
        if extracted is None:
            return ReportMetadata(
                report_path=report_path,
                available=True,
                parseable=False,
                parse_error="json_missing_report_text_field",
            )
        return parse_radiology_report(extracted, report_path=report_path)

    return parse_radiology_report(raw_text, report_path=report_path)


def audit_case(
    case_id: str,
    split: SplitName,
    brats_dir: Path,
    textbrats_dir: Path | None,
) -> CaseAuditRecord:
    """Audit MRI completeness, report parseability, and branch eligibility for one case."""
    case_dir = brats_dir / case_id
    mod_paths: dict[str, Path | None] = {}
    mod_exists: dict[str, bool] = {}
    mod_sizes: dict[str, int | None] = {}
    mod_aliases: dict[str, str | None] = {}

    for modality in ALL_MRI_MODALITIES:
        path, exists, size, alias_used = _find_modality_file(case_dir, case_id, modality)
        mod_paths[modality] = path
        mod_exists[modality] = exists
        mod_sizes[modality] = size
        mod_aliases[modality] = alias_used

    modalities = ModalityPaths(
        t1=mod_paths["t1"],
        t1ce=mod_paths["t1ce"],
        t2=mod_paths["t2"],
        flair=mod_paths["flair"],
        seg=mod_paths["seg"],
    )
    report = load_and_parse_report(textbrats_dir, case_id)
    eligibility = compute_branch_eligibility(mod_exists, report)

    return CaseAuditRecord(
        case_id=case_id,
        split=split,
        modalities=modalities,
        modality_exists=mod_exists,
        modality_sizes_bytes=mod_sizes,
        report=report,
        eligibility=eligibility,
        modality_aliases=mod_aliases,
    )


def compute_payload_sha256(payload: Mapping[str, object]) -> str:
    """Compute canonical SHA-256 hex digest over a JSON-serializable manifest payload."""
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def build_manifest(
    records: Sequence[CaseAuditRecord],
    validated_splits: Mapping[SplitName, tuple[str, ...]],
    expected_counts: Mapping[SplitName, int],
) -> dict[str, object]:
    """Build a SHA-256 locked split manifest dictionary from audited records."""
    split_order = {name: idx for idx, name in enumerate(VALID_SPLITS)}
    ordered_records = sorted(
        records, key=lambda r: (split_order[r.split], r.case_id)
    )

    branch_counts_overall = {
        "branch_a": sum(1 for r in ordered_records if r.eligibility.branch_a),
        "branch_b": sum(1 for r in ordered_records if r.eligibility.branch_b),
        "branch_c": sum(1 for r in ordered_records if r.eligibility.branch_c),
    }
    branch_counts_by_split: dict[str, dict[str, int]] = {}
    for split in VALID_SPLITS:
        subset = [r for r in ordered_records if r.split == split]
        branch_counts_by_split[split] = {
            "total": len(subset),
            "mri_complete": sum(1 for r in subset if r.mri_complete),
            "report_available": sum(1 for r in subset if r.report.available),
            "report_parseable": sum(1 for r in subset if r.report.parseable),
            "branch_a": sum(1 for r in subset if r.eligibility.branch_a),
            "branch_b": sum(1 for r in subset if r.eligibility.branch_b),
            "branch_c": sum(1 for r in subset if r.eligibility.branch_c),
        }

    aliases_applied: list[dict[str, str]] = []
    audit_warnings: list[str] = []
    for record in ordered_records:
        paths = record.modalities.as_str_dict()
        for mod in ALL_MRI_MODALITIES:
            alias_name = record.modality_aliases.get(mod)
            if alias_name is not None:
                aliases_applied.append(
                    {
                        "case_id": record.case_id,
                        "split": record.split,
                        "modality": mod,
                        "alias_used": alias_name,
                        "resolved_path": paths[mod] or "",
                    }
                )
                audit_warnings.append(
                    f"alias_used:{record.case_id}:{mod}:{alias_name}"
                )
        if not record.report.available:
            audit_warnings.append(
                f"branch_ab_excluded:{record.case_id}:missing_report"
            )
        elif not record.report.parseable:
            audit_warnings.append(
                f"branch_ab_excluded:{record.case_id}:unparseable_report:{record.report.parse_error}"
            )
        elif record.report.laterality is None:
            audit_warnings.append(
                f"missing_laterality_cue:{record.case_id}:locations={','.join(record.report.location_cues)}"
            )

    split_ids_obj = {s: list(validated_splits[s]) for s in VALID_SPLITS}
    payload: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "expected_split_counts": {s: int(expected_counts[s]) for s in VALID_SPLITS},
        "actual_split_counts": {s: len(validated_splits[s]) for s in VALID_SPLITS},
        "total_cases": len(ordered_records),
        "zero_leakage_verified": True,
        "required_mri_inputs": list(REQUIRED_MRI_INPUT_MODALITIES),
        "all_mri_modalities": list(ALL_MRI_MODALITIES),
        "known_modality_aliases": {
            f"{cid}:{mod}": list(aliases)
            for (cid, mod), aliases in sorted(KNOWN_MODALITY_ALIASES.items())
        },
        "aliases_applied": aliases_applied,
        "audit_warnings": audit_warnings,
        "splits_sha256": compute_payload_sha256(split_ids_obj),
        "branch_eligibility_counts": {
            "overall": branch_counts_overall,
            "by_split": branch_counts_by_split,
        },
        "split_ids": split_ids_obj,
        "cases": [r.to_manifest_dict() for r in ordered_records],
    }
    manifest_sha256 = compute_payload_sha256(payload)

    return {
        "manifest_sha256": manifest_sha256,
        "hash_algorithm": "sha256",
        "hash_scope": "canonical JSON serialization of payload",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "payload": payload,
    }


def write_audit_outputs(
    manifest: Mapping[str, object],
    records: Sequence[CaseAuditRecord],
    output_dir: Path,
) -> tuple[Path, Path]:
    """Write ``locked_split_manifest.json`` and ``data_audit_log.csv`` to ``output_dir``."""
    output_dir_resolved = output_dir.resolve()
    raw_dir_resolved = Path("data/raw").resolve()
    if output_dir_resolved == raw_dir_resolved or raw_dir_resolved in output_dir_resolved.parents:
        raise ValueError(
            f"Refusing to write audit artifacts inside read-only data/raw/: {output_dir}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / MANIFEST_FILENAME
    csv_path = output_dir / AUDIT_CSV_FILENAME

    manifest_text = json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    manifest_path.write_text(manifest_text, encoding="utf-8")

    split_order = {name: idx for idx, name in enumerate(VALID_SPLITS)}
    ordered_records = sorted(
        records, key=lambda r: (split_order[r.split], r.case_id)
    )
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(AUDIT_CSV_COLUMNS))
        writer.writeheader()
        for record in ordered_records:
            writer.writerow(record.to_csv_row())

    return manifest_path, csv_path


def verify_manifest_integrity(manifest_path: Path) -> bool:
    """Verify a locked split manifest's SHA-256 digest; raise ValueError on tampering."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "payload" not in data or "manifest_sha256" not in data:
        raise ValueError(f"Malformed manifest structure in {manifest_path}")
    recorded_hash = data["manifest_sha256"]
    computed_hash = compute_payload_sha256(data["payload"])
    if recorded_hash != computed_hash:
        raise ValueError(
            f"Manifest SHA-256 integrity check FAILED for {manifest_path}: "
            f"recorded={recorded_hash}, computed={computed_hash}"
        )
    return True


def run_audit(
    splits: Mapping[SplitName, Sequence[str]],
    brats_dir: Path,
    textbrats_dir: Path | None,
    *,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    expected_counts: Mapping[SplitName, int] | None = None,
) -> tuple[dict[str, object], list[CaseAuditRecord], Path, Path]:
    """Run full zero-leakage verification, dataset audit, and artifact export."""
    target_counts = (
        DEFAULT_EXPECTED_SPLIT_COUNTS if expected_counts is None else expected_counts
    )
    validated_splits = validate_zero_leakage(splits, expected_counts=target_counts)

    if not brats_dir.is_dir():
        raise FileNotFoundError(f"BraTS raw directory does not exist: {brats_dir}")

    records: list[CaseAuditRecord] = []
    for split in VALID_SPLITS:
        for case_id in validated_splits[split]:
            records.append(audit_case(case_id, split, brats_dir, textbrats_dir))

    manifest = build_manifest(records, validated_splits, target_counts)
    manifest_path, csv_path = write_audit_outputs(manifest, records, output_dir)
    return manifest, records, manifest_path, csv_path


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Audit BraTS 2020 + TextBraTS splits for zero leakage, MRI completeness, "
            "and report parseability; emit SHA-256 locked manifest JSON and audit CSV."
        )
    )
    parser.add_argument(
        "--brats-dir",
        type=Path,
        required=True,
        help="Read-only path to BraTS 2020 training cases directory.",
    )
    parser.add_argument(
        "--textbrats-dir",
        type=Path,
        default=None,
        help="Read-only path to TextBraTS radiology report directory.",
    )
    parser.add_argument(
        "--splits-json",
        type=Path,
        default=None,
        help="JSON file mapping 'train', 'val', 'test' to case ID arrays.",
    )
    parser.add_argument("--train-split", type=Path, default=None, help="Train IDs (.txt/.json).")
    parser.add_argument("--val-split", type=Path, default=None, help="Val IDs (.txt/.json).")
    parser.add_argument("--test-split", type=Path, default=None, help="Test IDs (.txt/.json).")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory for audit artifacts (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--expected-train",
        type=int,
        default=DEFAULT_EXPECTED_SPLIT_COUNTS["train"],
        help="Expected train split size (default: 220).",
    )
    parser.add_argument(
        "--expected-val",
        type=int,
        default=DEFAULT_EXPECTED_SPLIT_COUNTS["val"],
        help="Expected validation split size (default: 55).",
    )
    parser.add_argument(
        "--expected-test",
        type=int,
        default=DEFAULT_EXPECTED_SPLIT_COUNTS["test"],
        help="Expected test split size (default: 94).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for split auditing and manifest locking."""
    args = _parse_args(argv)
    has_json = args.splits_json is not None
    has_separate = any(p is not None for p in (args.train_split, args.val_split, args.test_split))

    if has_json == has_separate:
        raise ValueError(
            "Provide either --splits-json OR all three of --train-split/--val-split/--test-split"
        )

    if has_json:
        splits = load_splits_from_json(args.splits_json)
    else:
        if args.train_split is None or args.val_split is None or args.test_split is None:
            raise ValueError(
                "All three of --train-split, --val-split, and --test-split are required"
            )
        splits = {
            "train": load_split_ids(args.train_split),
            "val": load_split_ids(args.val_split),
            "test": load_split_ids(args.test_split),
        }

    expected_counts: dict[SplitName, int] = {
        "train": args.expected_train,
        "val": args.expected_val,
        "test": args.expected_test,
    }
    manifest, _records, manifest_path, csv_path = run_audit(
        splits=splits,
        brats_dir=args.brats_dir,
        textbrats_dir=args.textbrats_dir,
        output_dir=args.output_dir,
        expected_counts=expected_counts,
    )
    payload = manifest["payload"]
    print(f"Audit complete. Zero leakage verified.")
    print(f"Manifest: {manifest_path.as_posix()} (SHA-256: {manifest['manifest_sha256']})")
    print(f"Audit CSV: {csv_path.as_posix()}")
    if isinstance(payload, dict):
        print(f"Branch eligibility: {json.dumps(payload['branch_eligibility_counts'], sort_keys=True)}")
        print(f"Aliases applied: {json.dumps(payload['aliases_applied'], sort_keys=True)}")
        for warning in payload.get("audit_warnings", []):  # type: ignore[union-attr]
            print(f"WARNING: {warning}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
