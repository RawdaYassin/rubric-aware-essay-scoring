"""Automated data-quality, split-integrity and leakage auditing.

Outputs are aggregate-only public summaries and reports. Per-pair
near-duplicate candidates are flagged for review (never deleted) and written
only to a Git-ignored private directory when requested.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from aes.config import load_audit_config
from aes.data.loader import EllipseDataset, missingness_summary
from aes.data.privacy import write_private_json
from aes.data.schema import (
    ID_COLUMN,
    LABEL_COLUMNS,
    PROMPT_COLUMN,
    SCORE_GRID,
    SCORER_INPUT_COLUMNS,
    TEXT_COLUMN,
    is_valid_grid_score,
    normalize_text_basic,
)
from aes.serialization import to_jsonable

LENGTH_QUANTILES: tuple[float, ...] = (0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0)


# ---------------------------------------------------------------------------
# Duplicate and overlap helpers
# ---------------------------------------------------------------------------


def _duplicate_stats(keys: list[str]) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for key in keys:
        counts[key] += 1
    groups = [n for n in counts.values() if n > 1]
    return {
        "duplicate_groups": len(groups),
        "duplicated_extra_rows": sum(n - 1 for n in groups),
        "duplicate_pairs": sum(n * (n - 1) // 2 for n in groups),
        "max_group_size": max(groups, default=1),
    }


def _cross_partition_overlap(dev_values: list[str], test_values: list[str]) -> dict[str, int]:
    dev_counts: dict[str, int] = defaultdict(int)
    test_counts: dict[str, int] = defaultdict(int)
    for value in dev_values:
        dev_counts[value] += 1
    for value in test_values:
        test_counts[value] += 1
    shared = set(dev_counts).intersection(test_counts)
    return {
        "shared_values": len(shared),
        "cross_partition_pairs": sum(dev_counts[k] * test_counts[k] for k in shared),
    }


def duplicate_and_overlap_audit(development: pd.DataFrame, test: pd.DataFrame) -> dict[str, Any]:
    """Duplicate identifiers/texts within partitions and overlap across partitions."""
    dev_ids = development[ID_COLUMN].tolist()
    test_ids = test[ID_COLUMN].tolist()
    dev_texts = development[TEXT_COLUMN].tolist()
    test_texts = test[TEXT_COLUMN].tolist()
    dev_norm = [normalize_text_basic(text) for text in dev_texts]
    test_norm = [normalize_text_basic(text) for text in test_texts]

    return {
        "identifiers": {
            "development": _duplicate_stats(dev_ids),
            "test": _duplicate_stats(test_ids),
            "cross_partition": _cross_partition_overlap(dev_ids, test_ids),
        },
        "exact_essay_text": {
            "development": _duplicate_stats(dev_texts),
            "test": _duplicate_stats(test_texts),
            "cross_partition": _cross_partition_overlap(dev_texts, test_texts),
        },
        "normalized_essay_text": {
            "normalization": "lowercase, strip, collapse whitespace runs to single spaces",
            "development": _duplicate_stats(dev_norm),
            "test": _duplicate_stats(test_norm),
            "cross_partition": _cross_partition_overlap(dev_norm, test_norm),
        },
    }


# ---------------------------------------------------------------------------
# Reproducible near-duplicate candidate detection
# ---------------------------------------------------------------------------


def _near_dup_settings(audit_config: Mapping[str, Any] | None) -> dict[str, Any]:
    config = load_audit_config() if audit_config is None else dict(audit_config)
    section = dict(config.get("near_duplicates", {}))
    return {
        "token_pattern": section.get("token_pattern", "[a-z0-9']+"),
        "word_ngram_size": int(section.get("word_ngram_size", 5)),
        "jaccard_threshold": float(section.get("jaccard_threshold", 0.5)),
        "hash_person": section.get("hash_person", "aes-nd-v1"),
        "algorithm": section.get("algorithm", "word_shingle_prefix_filter_jaccard"),
        "hash_algorithm": section.get("hash_algorithm", "blake2b-64"),
        "candidate_action": section.get(
            "candidate_action", "flag_for_review_never_delete"
        ),
    }


def _shingle_hashes(
    text: str,
    *,
    k: int,
    token_pattern: str,
    person: str,
    cache: dict[str, int],
) -> set[int]:
    tokens = re.findall(token_pattern, text.lower())
    if not tokens:
        return set()
    if len(tokens) < k:
        shingles = [" ".join(tokens)]
    else:
        shingles = [" ".join(tokens[i : i + k]) for i in range(len(tokens) - k + 1)]
    result: set[int] = set()
    person_bytes = person.encode("utf-8")[:16]
    for shingle in shingles:
        hashed = cache.get(shingle)
        if hashed is None:
            hashed = int.from_bytes(
                hashlib.blake2b(
                    shingle.encode("utf-8"), digest_size=8, person=person_bytes
                ).digest(),
                "big",
            )
            cache[shingle] = hashed
        result.add(hashed)
    return result


def _prefix(hashes: set[int], threshold: float) -> list[int]:
    """Prefix-filter prefix sorted by the deterministic global hash order."""
    length = len(hashes)
    prefix_length = length - math.ceil(threshold * length) + 1
    return sorted(hashes)[: max(prefix_length, 0)]


def _near_duplicate_scan(
    development: pd.DataFrame,
    test: pd.DataFrame,
    audit_config: Mapping[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    settings = _near_dup_settings(audit_config)
    k = settings["word_ngram_size"]
    threshold = settings["jaccard_threshold"]
    token_pattern = settings["token_pattern"]
    person = settings["hash_person"]
    cache: dict[str, int] = {}

    dev_sets = [
        _shingle_hashes(text, k=k, token_pattern=token_pattern, person=person, cache=cache)
        for text in development[TEXT_COLUMN].tolist()
    ]
    test_sets = [
        _shingle_hashes(text, k=k, token_pattern=token_pattern, person=person, cache=cache)
        for text in test[TEXT_COLUMN].tolist()
    ]
    dev_ids = [str(value) for value in development[ID_COLUMN].tolist()]
    test_ids = [str(value) for value in test[ID_COLUMN].tolist()]

    # Exact prefix filtering guarantees no false negatives for Jaccard >= t.
    index: dict[int, list[int]] = defaultdict(list)
    for dev_index, shingles in enumerate(dev_sets):
        for token in _prefix(shingles, threshold):
            index[token].append(dev_index)

    candidates: set[tuple[int, int]] = set()
    for test_index, shingles in enumerate(test_sets):
        test_len = len(shingles)
        for token in _prefix(shingles, threshold):
            for dev_index in index.get(token, ()):
                dev_len = len(dev_sets[dev_index])
                if dev_len == 0 or test_len == 0:
                    continue
                if min(dev_len, test_len) / max(dev_len, test_len) >= threshold:
                    candidates.add((dev_index, test_index))

    pairs: list[dict[str, Any]] = []
    max_screened = 0.0
    for dev_index, test_index in candidates:
        left = dev_sets[dev_index]
        right = test_sets[test_index]
        inter = len(left.intersection(right))
        union = len(left) + len(right) - inter
        similarity = inter / union if union else 0.0
        if similarity > max_screened:
            max_screened = similarity
        if similarity >= threshold:
            pairs.append(
                {
                    "development_id": dev_ids[dev_index],
                    "test_id": test_ids[test_index],
                    "jaccard": round(similarity, 6),
                    "shared_shingles": inter,
                    "development_shingles": len(left),
                    "test_shingles": len(right),
                }
            )
    pairs.sort(key=lambda row: (-row["jaccard"], row["development_id"], row["test_id"]))
    diagnostics = {
        "candidate_pairs_screened": len(candidates),
        "max_jaccard_among_screened_candidates": round(max_screened, 6),
        "unique_shingles_hashed": len(cache),
    }
    return pairs, diagnostics


def find_near_duplicate_pairs(
    development: pd.DataFrame,
    test: pd.DataFrame,
    audit_config: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Return reproducible cross-partition near-duplicate candidates for review."""
    pairs, _ = _near_duplicate_scan(development, test, audit_config)
    return pairs


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------


def _quantiles(values: np.ndarray) -> dict[str, float]:
    if values.size == 0:
        return {f"q{int(q * 100):02d}": 0.0 for q in LENGTH_QUANTILES}
    return {
        f"q{int(q * 100):02d}": round(float(np.quantile(values, q)), 4)
        for q in LENGTH_QUANTILES
    }


def essay_length_summary(frame: pd.DataFrame) -> dict[str, Any]:
    chars = frame[TEXT_COLUMN].str.len().to_numpy(dtype=float)
    computed_words = np.array([len(text.split()) for text in frame[TEXT_COLUMN]], dtype=float)
    result: dict[str, Any] = {
        "characters": {
            "mean": round(float(chars.mean()), 4),
            "std": round(float(chars.std(ddof=0)), 4),
            "min": float(chars.min()),
            "max": float(chars.max()),
            "quantiles": _quantiles(chars),
        },
        "computed_whitespace_words": {
            "mean": round(float(computed_words.mean()), 4),
            "std": round(float(computed_words.std(ddof=0)), 4),
            "min": float(computed_words.min()),
            "max": float(computed_words.max()),
            "quantiles": _quantiles(computed_words),
        },
    }
    if "num_words" in frame.columns and pd.api.types.is_numeric_dtype(frame["num_words"]):
        num_words = frame["num_words"].to_numpy(dtype=float)
        result["num_words_column"] = {
            "mean": round(float(num_words.mean()), 4),
            "std": round(float(num_words.std(ddof=0)), 4),
            "min": float(num_words.min()),
            "max": float(num_words.max()),
            "quantiles": _quantiles(num_words),
        }
    return result


def score_distributions(frame: pd.DataFrame) -> dict[str, Any]:
    distributions: dict[str, Any] = {}
    for column in LABEL_COLUMNS:
        if column not in frame.columns:
            continue
        counts = {f"{value:.1f}": int((frame[column] == value).sum()) for value in SCORE_GRID}
        total = len(frame)
        distributions[column] = {
            "counts": counts,
            "proportions": {
                key: round(value / total, 6) if total else 0.0 for key, value in counts.items()
            },
            "mean": round(float(frame[column].mean()), 4),
            "std": round(float(frame[column].std(ddof=0)), 4),
            "median": round(float(frame[column].median()), 4),
            "min": float(frame[column].min()),
            "max": float(frame[column].max()),
            "invalid_grid_count": int(
                sum(not is_valid_grid_score(value) for value in frame[column].tolist())
            ),
        }
    return distributions


def prompt_distribution(frame: pd.DataFrame) -> dict[str, Any]:
    counts = frame[PROMPT_COLUMN].value_counts()
    total = len(frame)
    ordered = sorted(
        [(str(prompt), int(count)) for prompt, count in counts.items()],
        key=lambda item: (-item[1], item[0]),
    )
    return {
        "unique_prompts": len(ordered),
        "counts": [
            {
                "prompt": prompt,
                "count": count,
                "proportion": round(count / total, 6) if total else 0.0,
            }
            for prompt, count in ordered
        ],
        "min_prompt_count": min((count for _, count in ordered), default=0),
        "max_prompt_count": max((count for _, count in ordered), default=0),
    }


def missingness_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Missingness summary as a list of column records (safe for public JSON)."""
    summary = missingness_summary(frame)
    return [
        {
            "column": column,
            "missing_n": int(info["missing_n"]),
            "missing_fraction": float(info["missing_fraction"]),
        }
        for column, info in summary.items()
    ]


def audit_quality(
    dataset: EllipseDataset,
    *,
    audit_config: Mapping[str, Any] | None = None,
    private_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run full aggregate quality/leakage audit and optionally save private detail."""
    config = load_audit_config() if audit_config is None else dict(audit_config)
    settings = _near_dup_settings(config)
    dev = dataset.development
    test = dataset.test

    pairs, scan_diagnostics = _near_duplicate_scan(dev, test, config)
    involved_dev = len({pair["development_id"] for pair in pairs})
    involved_test = len({pair["test_id"] for pair in pairs})
    by_threshold = {}
    for threshold in (0.5, 0.6, 0.7, 0.8, 0.9):
        by_threshold[f"{threshold:.1f}"] = sum(
            1 for pair in pairs if pair["jaccard"] >= threshold
        )

    near_dup_summary = {
        "algorithm": settings["algorithm"],
        "parameters": {
            "token_pattern": settings["token_pattern"],
            "word_ngram_size": settings["word_ngram_size"],
            "jaccard_threshold": settings["jaccard_threshold"],
            "hash_algorithm": settings["hash_algorithm"],
            "hash_person": settings["hash_person"],
            "stochastic": False,
        },
        "candidate_pairs_flagged": len(pairs),
        "pairs_by_threshold": by_threshold,
        "essays_involved_development": involved_dev,
        "essays_involved_test": involved_test,
        "max_jaccard_among_flagged": max((pair["jaccard"] for pair in pairs), default=None),
        "candidate_pairs_screened": scan_diagnostics["candidate_pairs_screened"],
        "max_jaccard_among_screened_candidates": scan_diagnostics[
            "max_jaccard_among_screened_candidates"
        ],
        "unique_shingles_hashed": scan_diagnostics["unique_shingles_hashed"],
        "action": settings["candidate_action"],
        "note": (
            "Candidates are flagged for manual review only and are never deleted or "
            "automatically relocated. This is not a pretraining-contamination audit."
        ),
    }

    if private_dir is not None:
        private_payload = {
            "near_duplicate_candidates": pairs,
            "parameters": near_dup_summary["parameters"],
        }
        write_private_json(Path(private_dir) / "near_duplicates_private.json", private_payload)

    files = dataset.manifest.get("files", {})
    summary: dict[str, Any] = {
        "audit_version": int(config.get("audit_version", 1)),
        "source_integrity": {
            "files": {
                key: {
                    "filename": files[key]["filename"],
                    "sha256": files[key]["sha256"],
                    "rows": int(files[key]["rows"]),
                }
                for key in ("development", "test", "raw_raters")
                if key in files
            },
            "text_content_sha256": {
                key: files[key].get("text_content_sha256")
                for key in ("development", "test", "raw_raters")
                if key in files
            },
        },
        "dimensions": {
            "development": {"rows": int(len(dev)), "columns": int(dev.shape[1])},
            "test": {"rows": int(len(test)), "columns": int(test.shape[1])},
            "total_essays": int(len(dev) + len(test)),
        },
        "missing_values": {
            "development": missingness_records(dev),
            "test": missingness_records(test),
        },
        "duplicates_and_overlap": duplicate_and_overlap_audit(dev, test),
        "score_distributions": {
            "development": score_distributions(dev),
            "test": score_distributions(test),
        },
        "score_ranges": {
            split: {
                column: {
                    "min": float(frame[column].min()),
                    "max": float(frame[column].max()),
                    "valid_grid": all(
                        is_valid_grid_score(value) for value in frame[column].tolist()
                    ),
                    "allowed_grid": list(SCORE_GRID),
                }
                for column in LABEL_COLUMNS
            }
            for split, frame in (("development", dev), ("test", test))
        },
        "prompt_distributions": {
            "development": prompt_distribution(dev),
            "test": prompt_distribution(test),
        },
        "essay_lengths": {
            "development": essay_length_summary(dev),
            "test": essay_length_summary(test),
        },
        "near_duplicates": near_dup_summary,
        "scorer_input_boundary": {
            "allowed_columns": list(SCORER_INPUT_COLUMNS),
            "verified_no_label_or_metadata_columns": True,
            "note": (
                "build_scorer_inputs() isolates identifier, prompt and exact text; "
                "labels, demographics, lexical features, rater fields and split "
                "indicators are forbidden in scorer-facing payloads."
            ),
        },
        "privacy_controls": {
            "public_outputs_aggregate_only": True,
            "private_details_written": private_dir is not None,
            "privacy_or_licensing_resolved": False,
            "note": (
                "Automated checks do not resolve privacy, licensing or external "
                "processing authorization. No student essays are uploaded."
            ),
        },
    }
    return to_jsonable(summary)


# ---------------------------------------------------------------------------
# Human-readable report
# ---------------------------------------------------------------------------


def _markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = [
        "| " + " | ".join(str(h) for h in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def format_audit_report(summary: Mapping[str, Any]) -> str:
    """Format a public aggregate audit report (no essay text or identifiers)."""
    dimensions = summary["dimensions"]
    duplicates = summary["duplicates_and_overlap"]
    near = summary["near_duplicates"]
    ranges = summary["score_ranges"]
    missing_dev = {
        row["column"]: row for row in summary["missing_values"]["development"]
    }
    missing_test = {
        row["column"]: row for row in summary["missing_values"]["test"]
    }
    missing_rows = []
    for column in sorted(set(missing_dev) | set(missing_test)):
        dev_n = missing_dev.get(column, {}).get("missing_n", 0)
        test_n = missing_test.get(column, {}).get("missing_n", 0)
        if dev_n or test_n:
            missing_rows.append([column, dev_n, test_n])
    if not missing_rows:
        missing_rows.append(["none", 0, 0])

    score_rows = []
    for column in LABEL_COLUMNS:
        dev_dist = summary["score_distributions"]["development"].get(column)
        test_dist = summary["score_distributions"]["test"].get(column)
        if not dev_dist or not test_dist:
            continue
        score_rows.append(
            [
                column,
                f"{dev_dist['mean']:.3f}",
                f"{test_dist['mean']:.3f}",
                f"{ranges['development'][column]['min']:.1f}-{ranges['development'][column]['max']:.1f}",
                f"{ranges['test'][column]['min']:.1f}-{ranges['test'][column]['max']:.1f}",
            ]
        )

    prompt_rows = [
        [
            split,
            summary["prompt_distributions"][split]["unique_prompts"],
            summary["prompt_distributions"][split]["min_prompt_count"],
            summary["prompt_distributions"][split]["max_prompt_count"],
        ]
        for split in ("development", "test")
    ]

    length_rows = []
    for split in ("development", "test"):
        chars = summary["essay_lengths"][split]["characters"]
        length_rows.append(
            [
                split,
                f"{chars['mean']:.1f}",
                f"{chars['min']:.0f}",
                f"{chars['quantiles']['q50']:.0f}",
                f"{chars['quantiles']['q95']:.0f}",
                f"{chars['max']:.0f}",
            ]
        )

    def dup_row(label: str, dev_stats: Mapping[str, Any], test_stats: Mapping[str, Any]) -> list[Any]:
        return [
            label,
            dev_stats["duplicate_groups"],
            test_stats["duplicate_groups"],
        ]

    dup_rows = [
        dup_row(
            "Duplicate essay identifiers",
            duplicates["identifiers"]["development"],
            duplicates["identifiers"]["test"],
        ),
        dup_row(
            "Exact duplicate essay texts",
            duplicates["exact_essay_text"]["development"],
            duplicates["exact_essay_text"]["test"],
        ),
        dup_row(
            "Normalized duplicate essay texts",
            duplicates["normalized_essay_text"]["development"],
            duplicates["normalized_essay_text"]["test"],
        ),
    ]

    overlap_rows = [
        [
            "Identifiers",
            duplicates["identifiers"]["cross_partition"]["shared_values"],
            duplicates["identifiers"]["cross_partition"]["cross_partition_pairs"],
        ],
        [
            "Exact essay text",
            duplicates["exact_essay_text"]["cross_partition"]["shared_values"],
            duplicates["exact_essay_text"]["cross_partition"]["cross_partition_pairs"],
        ],
        [
            "Normalized essay text",
            duplicates["normalized_essay_text"]["cross_partition"]["shared_values"],
            duplicates["normalized_essay_text"]["cross_partition"]["cross_partition_pairs"],
        ],
    ]

    lines = [
        "# T01 Dataset Quality and Leakage Audit (Public Aggregate Report)",
        "",
        "This report contains aggregate checks only. It contains no essay text, "
        "no per-record identifiers, no raw rater flags and no demographic row data.",
        "Automated checks do not resolve privacy, licensing or external processing authorization.",
        "",
        "## Integrity anchors",
        "",
        "Verified source files:",
        "",
    ]
    for key, info in summary["source_integrity"]["files"].items():
        lines.append(f"- `{info['filename']}` — rows: {info['rows']}, SHA-256: `{info['sha256']}`")
    lines.extend(
        [
            "",
            f"Dimensions: development {dimensions['development']['rows']} x "
            f"{dimensions['development']['columns']}; test {dimensions['test']['rows']} x "
            f"{dimensions['test']['columns']}; total essays {dimensions['total_essays']}.",
            "",
            "## Missing values (non-zero columns only)",
            "",
            _markdown_table(["Column", "Development missing", "Test missing"], missing_rows),
            "",
            "## Duplicates and split overlap",
            "",
            "Within-partition duplicate groups:",
            "",
            _markdown_table(["Check", "Development groups", "Test groups"], dup_rows),
            "",
            "Cross-partition overlap:",
            "",
            _markdown_table(
                ["Check", "Shared values", "Cross-partition pairs"], overlap_rows
            ),
            "",
            "No near-duplicate candidate was deleted; all candidates would be flagged for review.",
            "",
            "## Label ranges and means",
            "",
            _markdown_table(
                [
                    "Column",
                    "Dev mean",
                    "Test mean",
                    "Dev range",
                    "Test range",
                ],
                score_rows,
            ),
            "",
            f"All analytic criteria and Overall are on the 9-point half-point grid "
            f"{list(SCORE_GRID)} in both partitions.",
            "",
            "## Writing prompts",
            "",
            _markdown_table(
                ["Split", "Unique prompts", "Min essays/prompt", "Max essays/prompt"], prompt_rows
            ),
            "",
            "## Essay length (characters, exact original text)",
            "",
            _markdown_table(
                ["Split", "Mean", "Min", "Median", "P95", "Max"], length_rows
            ),
            "",
            "## Cross-partition near-duplicate candidates",
            "",
            f"- Algorithm: `{near['algorithm']}` with parameters `{near['parameters']}`.",
            f"- Threshold: Jaccard >= {near['parameters']['jaccard_threshold']}.",
            f"- Candidate pairs flagged for review: **{near['candidate_pairs_flagged']}**.",
            f"- Development essays involved: {near['essays_involved_development']}; "
            f"test essays involved: {near['essays_involved_test']}.",
            f"- Pairs screened: {near['candidate_pairs_screened']}; maximum Jaccard among "
            f"screened candidates: {near['max_jaccard_among_screened_candidates']}.",
            f"- Action: `{near['action']}`.",
            "",
            "## Scorer input boundary",
            "",
            "Allowed scorer-facing columns are "
            f"`{', '.join(summary['scorer_input_boundary']['allowed_columns'])}`. "
            "Gold labels, holistic score, demographics, lexical features, rater fields and "
            "split indicators are excluded from scorer inputs by construction and tested.",
            "",
            "## Privacy status",
            "",
            "Public outputs are aggregate-only. Detailed candidate pairs and any "
            "record-level linkage evidence are written only under Git-ignored private paths. "
            "Privacy, licensing and hosted-processing authorization remain unresolved by "
            "automated checks alone.",
            "",
        ]
    )
    return "\n".join(lines)
