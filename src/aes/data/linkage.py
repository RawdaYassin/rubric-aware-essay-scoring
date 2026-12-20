"""Reproducible human-rater linkage and preliminary privacy eligibility audit.

This module links final development/test essays to the raw individual-rater
file by identifier, audits text correspondence and average-vs-final score
agreement, counts invalid/missing individual ratings and existing privacy
flags, and writes aggregate public findings plus restricted private ledgers.

It deliberately does NOT calculate the final experimental human reliability
benchmark (human-human QWK/MAE) and does not silently equate linked raw
ratings with final published ratings. Automated checks do not resolve privacy,
licensing or hosted-processing authorization.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from aes.config import load_audit_config
from aes.data.loader import EllipseDataset
from aes.data.privacy import write_private_json
from aes.data.schema import (
    CRITERIA,
    ID_COLUMN,
    OVERALL_COLUMN,
    RAW_CRITERION_SCORE_COLUMNS,
    RAW_FLAG_COLUMNS,
    RAW_ID_COLUMN,
    RAW_RATER_1_COLUMN,
    RAW_RATER_2_COLUMN,
    RAW_SCORE_COLUMNS,
    RAW_TEXT_COLUMN,
    TEXT_COLUMN,
    is_valid_grid_score,
    normalize_text_basic,
    parse_score,
)
from aes.serialization import to_jsonable


# Verified values from docs/04_Dataset_Audit_and_EDA.md (20 Dec 2026).
DOCUMENTED_LINKAGE_FINDINGS: dict[str, Any] = {
    "raw_rows": 8890,
    "raw_missing_identifier_rows": 2408,
    "raw_non_missing_identifier_rows": 6482,
    "raw_unique_non_missing_identifiers": 6482,
    "development_final_rows": 3911,
    "test_final_rows": 2571,
    "development_linked_rows": 3897,
    "test_linked_rows": 2571,
    "test_exact_text_matches": 78,
    "test_equal_Cohesion": 2529,
    "test_equal_Syntax": 2522,
    "test_equal_Vocabulary": 2540,
    "test_equal_Phraseology": 2526,
    "test_equal_Grammar": 2525,
    "test_equal_Conventions": 2524,
    "test_flag_1_positive": 16,
    "test_flag_2_positive": 42,
    "test_flag_overlap_both": 5,
    "test_flag_union_any": 53,
}


def _is_missing_scalar(value: Any) -> bool:
    """True for None, blank strings and scalar pandas missing sentinels."""
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip() == ""
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):  # pragma: no cover - defensive for exotic types
        return False


def _is_valid_raw_rating(value: Any) -> bool:
    """True iff a raw individual rating parses and lies on the allowed grid."""
    if _is_missing_scalar(value):
        return False
    try:
        number = parse_score(value)
    except (ValueError, TypeError):
        return False
    return is_valid_grid_score(number)


def _score_audit(raw_frame: pd.DataFrame) -> dict[str, Any]:
    """Audit raw individual ratings across all score columns."""
    per_column: dict[str, Any] = {}
    invalid_rows_analytic: set[int] = set()
    missing_rows_analytic: set[int] = set()
    analytic_columns = set(RAW_CRITERION_SCORE_COLUMNS)
    for column in RAW_SCORE_COLUMNS:
        counts = {"valid_n": 0, "invalid_n": 0, "missing_n": 0}
        for position, value in enumerate(raw_frame[column].tolist()):
            if _is_missing_scalar(value):
                counts["missing_n"] += 1
                if column in analytic_columns:
                    missing_rows_analytic.add(position)
                continue
            try:
                number = parse_score(value)
            except (ValueError, TypeError):
                counts["invalid_n"] += 1
                if column in analytic_columns:
                    invalid_rows_analytic.add(position)
                continue
            if is_valid_grid_score(number):
                counts["valid_n"] += 1
            else:
                counts["invalid_n"] += 1
                if column in analytic_columns:
                    invalid_rows_analytic.add(position)
        per_column[column] = counts
    return {
        "rows": int(len(raw_frame)),
        "per_column": per_column,
        "rows_with_any_invalid_analytic_rating_n": len(invalid_rows_analytic),
        "rows_with_any_missing_analytic_rating_n": len(missing_rows_analytic),
        "rows_with_any_invalid_or_missing_analytic_rating_n": len(
            invalid_rows_analytic | missing_rows_analytic
        ),
        "note": (
            "Raw individual ratings must lie on the 1.0-5.0 half-point grid; "
            "zero, out-of-range, non-grid and missing values are counted as invalid."
        ),
    }


def _linked_subset(
    final_frame: pd.DataFrame,
    raw_frame: pd.DataFrame,
    split: str,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], list[dict[str, Any]]]:
    """Build linked final/raw aligned frames and per-record private ledger rows."""
    raw_ids = raw_frame[RAW_ID_COLUMN].astype(str).str.strip().tolist()
    raw_lookup: dict[str, list[int]] = {}
    for position, raw_id in enumerate(raw_ids):
        if raw_id != "":
            raw_lookup.setdefault(raw_id, []).append(position)

    final_ids = final_frame[ID_COLUMN].astype(str).tolist()
    final_texts = final_frame[TEXT_COLUMN].astype(str).tolist()
    final_labels = {
        criterion: final_frame[criterion].astype(float).tolist()
        for criterion in CRITERIA
    }
    raw_texts = raw_frame[RAW_TEXT_COLUMN].astype(str).tolist()
    raw_flag_1 = raw_frame[RAW_FLAG_COLUMNS[0]].astype(int).tolist()
    raw_flag_2 = raw_frame[RAW_FLAG_COLUMNS[1]].astype(int).tolist()
    raw_scores = {
        criterion: (
            raw_frame[f"{criterion}_1"].tolist(),
            raw_frame[f"{criterion}_2"].tolist(),
        )
        for criterion in CRITERIA
    }

    linked_final_positions: list[int] = []
    linked_raw_positions: list[int] = []
    ledger: list[dict[str, Any]] = []
    missing_raw_link_ids: list[str] = []
    duplicate_link_rows: list[dict[str, Any]] = []

    for position, final_id in enumerate(final_ids):
        matches = raw_lookup.get(final_id, [])
        record: dict[str, Any] = {
            "split": split,
            "text_id_kaggle": final_id,
            "raw_match_count": len(matches),
            "linkage_status": None,
            "text_correspondence": None,
            "privacy_flag_1": None,
            "privacy_flag_2": None,
            "privacy_flag_any": False,
            "invalid_or_missing_analytic_criteria": [],
            "raw_average_disagrees_criteria": [],
        }
        if len(matches) == 0:
            record["linkage_status"] = "missing_raw_link"
            missing_raw_link_ids.append(final_id)
            ledger.append(record)
            continue
        if len(matches) > 1:
            record["linkage_status"] = "duplicate_raw_identifier"
            duplicate_link_rows.append(
                {"split": split, "text_id_kaggle": final_id, "raw_match_count": len(matches)}
            )
            ledger.append(record)
            continue

        raw_position = matches[0]
        linked_final_positions.append(position)
        linked_raw_positions.append(raw_position)
        record["linkage_status"] = "linked"
        record["raw_identifier"] = final_id
        final_text = final_texts[position]
        raw_text = raw_texts[raw_position]
        if final_text == raw_text:
            correspondence = "exact"
        elif normalize_text_basic(final_text) == normalize_text_basic(raw_text):
            correspondence = "normalized_only"
        else:
            correspondence = "mismatch"
        record["text_correspondence"] = correspondence

        flag1 = raw_flag_1[raw_position]
        flag2 = raw_flag_2[raw_position]
        record["privacy_flag_1"] = flag1
        record["privacy_flag_2"] = flag2
        record["privacy_flag_any"] = bool(flag1 == 1 or flag2 == 1)

        for criterion in CRITERIA:
            rater_1_values, rater_2_values = raw_scores[criterion]
            r1 = rater_1_values[raw_position]
            r2 = rater_2_values[raw_position]
            if not (_is_valid_raw_rating(r1) and _is_valid_raw_rating(r2)):
                record["invalid_or_missing_analytic_criteria"].append(criterion)
                continue
            average = (parse_score(r1) + parse_score(r2)) / 2.0
            if abs(average - final_labels[criterion][position]) > 1e-9:
                record["raw_average_disagrees_criteria"].append(criterion)
        ledger.append(record)

    if linked_final_positions:
        aligned_final = final_frame.iloc[linked_final_positions].reset_index(drop=True)
        aligned_raw = raw_frame.iloc[linked_raw_positions].reset_index(drop=True)
    else:
        aligned_final = final_frame.iloc[0:0].copy()
        aligned_raw = raw_frame.iloc[0:0].copy()

    linkage_stats = {
        "final_rows": int(len(final_frame)),
        "linked_rows": int(len(linked_final_positions)),
        "missing_raw_link_rows": int(len(missing_raw_link_ids)),
        "duplicate_identifier_match_rows": int(len(duplicate_link_rows)),
        "linkage_rate": (
            round(len(linked_final_positions) / len(final_frame), 6) if len(final_frame) else 0.0
        ),
    }
    return aligned_final, aligned_raw, linkage_stats, ledger


def _linked_audits(aligned_final: pd.DataFrame, aligned_raw: pd.DataFrame) -> dict[str, Any]:
    n = len(aligned_final)
    if n == 0:
        return {
            "linked_rows": 0,
            "text_correspondence": {
                "exact_n": 0,
                "normalized_only_n": 0,
                "mismatch_n": 0,
                "exact_rate": 0.0,
                "normalized_or_exact_n": 0,
                "normalized_or_exact_rate": 0.0,
            },
            "average_vs_final": {},
            "overall_average_vs_final": {},
            "rows_with_any_analytic_disagreement_n": 0,
            "rows_with_any_analytic_disagreement_rate": 0.0,
            "rows_with_complete_six_criterion_agreement_n": 0,
            "rows_with_complete_six_criterion_agreement_rate": 0.0,
            "rows_with_any_invalid_or_missing_analytic_rating_n": 0,
            "rater_identities": {},
            "privacy_flags": {},
        }

    final_texts = aligned_final[TEXT_COLUMN].astype(str).tolist()
    raw_texts = aligned_raw[RAW_TEXT_COLUMN].astype(str).tolist()
    exact_n = sum(a == b for a, b in zip(final_texts, raw_texts))
    normalized_n = sum(
        normalize_text_basic(a) == normalize_text_basic(b)
        for a, b in zip(final_texts, raw_texts)
    )
    normalized_only_n = normalized_n - exact_n
    mismatch_n = n - normalized_n

    final_labels = {
        criterion: aligned_final[criterion].astype(float).tolist()
        for criterion in CRITERIA
    }
    raw_scores = {
        criterion: (
            aligned_raw[f"{criterion}_1"].tolist(),
            aligned_raw[f"{criterion}_2"].tolist(),
        )
        for criterion in CRITERIA
    }

    any_disagreement = 0
    complete_agreement = 0
    any_invalid_or_missing = 0
    for position in range(n):
        row_invalid = False
        row_disagreement = False
        row_comparable_all = True
        for criterion in CRITERIA:
            rater_1_values, rater_2_values = raw_scores[criterion]
            r1 = rater_1_values[position]
            r2 = rater_2_values[position]
            if not (_is_valid_raw_rating(r1) and _is_valid_raw_rating(r2)):
                row_invalid = True
                row_comparable_all = False
                continue
            average = (parse_score(r1) + parse_score(r2)) / 2.0
            if abs(average - final_labels[criterion][position]) > 1e-9:
                row_disagreement = True
        if row_invalid:
            any_invalid_or_missing += 1
        if row_disagreement:
            any_disagreement += 1
        if row_comparable_all and not row_disagreement:
            complete_agreement += 1

    average_vs_final: dict[str, Any] = {}
    for criterion in CRITERIA:
        rater_1_values, rater_2_values = raw_scores[criterion]
        valid_r1 = [_is_valid_raw_rating(value) for value in rater_1_values]
        valid_r2 = [_is_valid_raw_rating(value) for value in rater_2_values]
        valid_r1_n = int(sum(valid_r1))
        valid_r2_n = int(sum(valid_r2))
        comparable = [
            (
                parse_score(rater_1_values[i]),
                parse_score(rater_2_values[i]),
                final_labels[criterion][i],
            )
            for i in range(n)
            if valid_r1[i] and valid_r2[i]
        ]
        comparable_n = len(comparable)
        if comparable_n:
            values = np.asarray(comparable, dtype=float)
            averages = (values[:, 0] + values[:, 1]) / 2.0
            differences = np.abs(averages - values[:, 2])
            equal_n = int(np.sum(differences <= 1e-9))
            different_n = comparable_n - equal_n
            mean_abs = float(differences.mean())
            max_abs = float(differences.max())
        else:
            equal_n = different_n = 0
            mean_abs = max_abs = 0.0
        average_vs_final[criterion] = {
            "linked_rows": int(n),
            "comparable_valid_rows": comparable_n,
            "valid_rater_1_n": valid_r1_n,
            "valid_rater_2_n": valid_r2_n,
            "equal_n": equal_n,
            "different_n": different_n,
            "agreement_rate": round(equal_n / comparable_n, 6) if comparable_n else 0.0,
            "mean_abs_difference": round(mean_abs, 6),
            "max_abs_difference": round(max_abs, 6),
            "arithmetic_mean_equals_final_n": equal_n,
            "arithmetic_mean_equals_final_out_of_linked_n": n,
        }

    # Holistic Overall is separately rated; include as a diagnostic only.
    overall_1 = aligned_raw["Overall_1"].tolist()
    overall_2 = aligned_raw["Overall_2"].tolist()
    final_overall = aligned_final[OVERALL_COLUMN].astype(float).tolist()
    overall_comparable_values = [
        (parse_score(overall_1[i]), parse_score(overall_2[i]), final_overall[i])
        for i in range(n)
        if _is_valid_raw_rating(overall_1[i]) and _is_valid_raw_rating(overall_2[i])
    ]
    overall_comparable = len(overall_comparable_values)
    if overall_comparable:
        values = np.asarray(overall_comparable_values, dtype=float)
        diffs = np.abs((values[:, 0] + values[:, 1]) / 2.0 - values[:, 2])
        overall_equal = int(np.sum(diffs <= 1e-9))
        overall_audit = {
            "comparable_valid_rows": overall_comparable,
            "equal_n": overall_equal,
            "different_n": overall_comparable - overall_equal,
            "agreement_rate": round(overall_equal / overall_comparable, 6),
            "mean_abs_difference": round(float(diffs.mean()), 6),
            "max_abs_difference": round(float(diffs.max()), 6),
        }
    else:
        overall_audit = {
            "comparable_valid_rows": 0,
            "equal_n": 0,
            "different_n": 0,
            "agreement_rate": 0.0,
            "mean_abs_difference": 0.0,
            "max_abs_difference": 0.0,
        }

    flag1 = [int(value) for value in aligned_raw[RAW_FLAG_COLUMNS[0]].tolist()]
    flag2 = [int(value) for value in aligned_raw[RAW_FLAG_COLUMNS[1]].tolist()]
    flag_1_positive_n = sum(value == 1 for value in flag1)
    flag_2_positive_n = sum(value == 1 for value in flag2)
    both_positive_n = sum(
        first == 1 and second == 1 for first, second in zip(flag1, flag2)
    )
    either_positive_n = sum(
        first == 1 or second == 1 for first, second in zip(flag1, flag2)
    )
    privacy_flags = {
        "flag_1_positive_n": int(flag_1_positive_n),
        "flag_2_positive_n": int(flag_2_positive_n),
        "both_flags_positive_n": int(both_positive_n),
        "either_flag_positive_n": int(either_positive_n),
        "either_flag_positive_rate": round(either_positive_n / n, 6) if n else 0.0,
    }

    rater1 = aligned_raw[RAW_RATER_1_COLUMN].astype(str).tolist()
    rater2 = aligned_raw[RAW_RATER_2_COLUMN].astype(str).tolist()
    rater_identities = {
        "rater_1_unique_n": int(len(set(rater1))),
        "rater_2_unique_n": int(len(set(rater2))),
        "same_rater_pair_n": int(sum(a == b for a, b in zip(rater1, rater2))),
        "missing_rater_1_n": int(sum(not value.strip() for value in rater1)),
        "missing_rater_2_n": int(sum(not value.strip() for value in rater2)),
    }

    return {
        "linked_rows": int(n),
        "text_correspondence": {
            "exact_n": int(exact_n),
            "exact_rate": round(exact_n / n, 6),
            "normalized_only_n": int(normalized_only_n),
            "mismatch_n": int(mismatch_n),
            "normalized_or_exact_n": int(normalized_n),
            "normalized_or_exact_rate": round(normalized_n / n, 6),
            "normalization_definition": "lowercase, strip, collapse whitespace runs to single spaces",
        },
        "average_vs_final": average_vs_final,
        "overall_average_vs_final": overall_audit,
        "rows_with_any_analytic_disagreement_n": int(any_disagreement),
        "rows_with_any_analytic_disagreement_rate": round(any_disagreement / n, 6),
        "rows_with_complete_six_criterion_agreement_n": int(complete_agreement),
        "rows_with_complete_six_criterion_agreement_rate": round(complete_agreement / n, 6),
        "rows_with_any_invalid_or_missing_analytic_rating_n": int(any_invalid_or_missing),
        "rater_identities": rater_identities,
        "privacy_flags": privacy_flags,
    }


def _summarize_eligibility(
    ledger: list[dict[str, Any]],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    quarantine_reason_names = list(
        config.get("preliminary_eligibility", {}).get(
            "quarantine_reasons",
            [
                "privacy_flag_positive",
                "missing_raw_link",
                "duplicate_raw_identifier",
                "invalid_or_missing_raw_rating",
            ],
        )
    )
    review_reason_names = list(
        config.get("preliminary_eligibility", {}).get(
            "review_reasons",
            ["raw_text_not_exact", "raw_average_disagrees_with_final_label"],
        )
    )
    per_split: dict[str, Any] = {}
    for split in ("development", "test"):
        rows = [row for row in ledger if row["split"] == split]
        quarantine_counts: Counter[str] = Counter()
        review_counts: Counter[str] = Counter()
        quarantined_n = 0
        review_flagged_n = 0
        review_required_n = 0
        clean_n = 0
        not_quarantined_n = 0
        for row in rows:
            quarantine_reasons: list[str] = []
            review_reasons: list[str] = []
            if row["linkage_status"] == "missing_raw_link":
                quarantine_reasons.append("missing_raw_link")
            elif row["linkage_status"] == "duplicate_raw_identifier":
                quarantine_reasons.append("duplicate_raw_identifier")
            else:
                if row["privacy_flag_any"]:
                    quarantine_reasons.append("privacy_flag_positive")
                if row["invalid_or_missing_analytic_criteria"]:
                    quarantine_reasons.append("invalid_or_missing_raw_rating")
                if row["text_correspondence"] != "exact":
                    review_reasons.append("raw_text_not_exact")
                if row["raw_average_disagrees_criteria"]:
                    review_reasons.append("raw_average_disagrees_with_final_label")
            row["quarantine_reasons"] = sorted(quarantine_reasons)
            row["review_reasons"] = sorted(review_reasons)
            row["preliminary_status"] = (
                "quarantined"
                if quarantine_reasons
                else ("review_required" if review_reasons else "preliminary_clean")
            )
            if quarantine_reasons:
                quarantined_n += 1
                for reason in quarantine_reasons:
                    quarantine_counts[reason] += 1
            else:
                not_quarantined_n += 1
                if review_reasons:
                    review_required_n += 1
                else:
                    clean_n += 1
            if review_reasons:
                review_flagged_n += 1
                for reason in review_reasons:
                    review_counts[reason] += 1
        per_split[split] = {
            "final_rows": len(rows),
            "quarantined_records_n": quarantined_n,
            "quarantine_reason_counts": {
                reason: int(quarantine_counts.get(reason, 0)) for reason in quarantine_reason_names
            },
            "review_required_records_n": review_required_n,
            "records_with_any_review_flag_n": review_flagged_n,
            "review_reason_counts": {
                reason: int(review_counts.get(reason, 0)) for reason in review_reason_names
            },
            "preliminary_clean_records_n": clean_n,
            "preliminary_not_quarantined_records_n": not_quarantined_n,
            "quarantined_share": round(quarantined_n / len(rows), 6) if rows else 0.0,
        }
    combined = {
        "final_rows": sum(per_split[s]["final_rows"] for s in per_split),
        "quarantined_records_n": sum(per_split[s]["quarantined_records_n"] for s in per_split),
        "review_required_records_n": sum(
            per_split[s]["review_required_records_n"] for s in per_split
        ),
        "records_with_any_review_flag_n": sum(
            per_split[s]["records_with_any_review_flag_n"] for s in per_split
        ),
        "preliminary_clean_records_n": sum(
            per_split[s]["preliminary_clean_records_n"] for s in per_split
        ),
        "preliminary_not_quarantined_records_n": sum(
            per_split[s]["preliminary_not_quarantined_records_n"] for s in per_split
        ),
    }
    return {
        "status_version": int(
            config.get("preliminary_eligibility", {}).get("status_version", 1)
        ),
        "quarantine_reason_definitions": {
            "privacy_flag_positive": "linked raw identifying-information flag 1 or 2 is positive",
            "missing_raw_link": "no non-missing raw identifier matches this final essay ID",
            "duplicate_raw_identifier": "multiple raw rows share the matched identifier",
            "invalid_or_missing_raw_rating": (
                "linked raw record has missing or out-of-grid individual analytic rating"
            ),
        },
        "review_reason_definitions": {
            "raw_text_not_exact": (
                "linked raw text is not character-for-character identical to final text"
            ),
            "raw_average_disagrees_with_final_label": (
                "at least one criterion raw pair arithmetic mean differs from final released label"
            ),
        },
        "per_split": per_split,
        "combined": combined,
        "note": (
            "Preliminary audit only. Quarantine flags are for manual review and conservative "
            "exclusion from hosted processing/sampling until resolved; they do not assert "
            "misconduct or PII presence in final text. Final eligibility rules and sample "
            "remain unfrozen."
        ),
    }


def verify_documented_findings(summary: Mapping[str, Any]) -> dict[str, Any]:
    """Cross-check verified aggregate findings against docs/04_Dataset_Audit_and_EDA.md."""
    observed = {
        "raw_rows": summary["raw_file_overview"]["raw_rows"],
        "raw_missing_identifier_rows": summary["raw_file_overview"]["missing_identifier_rows"],
        "raw_non_missing_identifier_rows": summary["raw_file_overview"][
            "non_missing_identifier_rows"
        ],
        "raw_unique_non_missing_identifiers": summary["raw_file_overview"][
            "unique_non_missing_identifiers"
        ],
        "development_final_rows": summary["linkage_by_split"]["development"]["final_rows"],
        "test_final_rows": summary["linkage_by_split"]["test"]["final_rows"],
        "development_linked_rows": summary["linkage_by_split"]["development"]["linked_rows"],
        "test_linked_rows": summary["linkage_by_split"]["test"]["linked_rows"],
        "test_exact_text_matches": summary["text_correspondence"]["test"]["exact_n"],
    }
    for criterion in CRITERIA:
        observed[f"test_equal_{criterion}"] = summary["average_vs_final"]["test"][criterion][
            "equal_n"
        ]
    test_flags = summary["privacy_flags"]["linked_by_split"]["test"]
    observed.update(
        {
            "test_flag_1_positive": test_flags["flag_1_positive_n"],
            "test_flag_2_positive": test_flags["flag_2_positive_n"],
            "test_flag_overlap_both": test_flags["both_flags_positive_n"],
            "test_flag_union_any": test_flags["either_flag_positive_n"],
        }
    )
    checks = []
    all_matched = True
    for name, expected in DOCUMENTED_LINKAGE_FINDINGS.items():
        actual = observed.get(name)
        matched = actual == expected
        all_matched = all_matched and matched
        checks.append(
            {
                "finding": name,
                "documented_value": expected,
                "observed_value": actual,
                "matches": matched,
            }
        )
    return {"all_checks_matched": all_matched, "checks": checks}


def audit_linkage(
    dataset: EllipseDataset,
    *,
    audit_config: Mapping[str, Any] | None = None,
    private_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run linkage, raw-score validity, privacy-flag and eligibility audits."""
    if dataset.raw is None:
        raise ValueError("Raw rater file is required for linkage auditing; load with include_raw=True")
    config = load_audit_config() if audit_config is None else dict(audit_config)
    raw = dataset.raw

    raw_ids = raw[RAW_ID_COLUMN].astype(str).str.strip()
    non_missing_mask = raw_ids.ne("")
    non_missing_ids = raw_ids[non_missing_mask]
    duplicate_id_counts = non_missing_ids.value_counts()
    duplicate_values = duplicate_id_counts[duplicate_id_counts > 1]
    final_all_ids = set(dataset.development[ID_COLUMN].astype(str)).union(
        set(dataset.test[ID_COLUMN].astype(str))
    )
    raw_non_missing_set = set(non_missing_ids)
    raw_ids_not_in_final = raw_non_missing_set - final_all_ids
    final_ids_not_in_raw = final_all_ids - raw_non_missing_set

    raw_overview = {
        "raw_rows": int(len(raw)),
        "missing_identifier_rows": int((~non_missing_mask).sum()),
        "non_missing_identifier_rows": int(non_missing_mask.sum()),
        "unique_non_missing_identifiers": int(non_missing_ids.nunique()),
        "duplicate_identifier_values_n": int(len(duplicate_values)),
        "duplicate_identifier_rows_n": int(duplicate_values.sum()),
        "duplicate_identifier_extra_rows_n": int(
            (duplicate_values - 1).clip(lower=0).sum()
        ),
        "raw_non_missing_ids_not_in_final_n": int(len(raw_ids_not_in_final)),
        "final_ids_absent_from_raw_n": int(len(final_ids_not_in_raw)),
        "final_ids_absent_from_raw_by_split": {
            "development": int(
                len(
                    set(dataset.development[ID_COLUMN].astype(str))
                    .difference(raw_non_missing_set)
                )
            ),
            "test": int(
                len(
                    set(dataset.test[ID_COLUMN].astype(str)).difference(raw_non_missing_set)
                )
            ),
        },
    }

    all_ledger: list[dict[str, Any]] = []
    linked_frames: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}
    linkage_by_split: dict[str, Any] = {}
    audit_by_split: dict[str, Any] = {}
    for split in ("development", "test"):
        final_frame = dataset.split(split)
        aligned_final, aligned_raw, stats, ledger = _linked_subset(final_frame, raw, split)
        linked_frames[split] = (aligned_final, aligned_raw)
        linkage_by_split[split] = stats
        audit_by_split[split] = _linked_audits(aligned_final, aligned_raw)
        all_ledger.extend(ledger)

    # Combine linked test/development subsets for overall diagnostic summaries.
    combined_final = pd.concat(
        [linked_frames["development"][0], linked_frames["test"][0]], ignore_index=True
    )
    combined_raw = pd.concat(
        [linked_frames["development"][1], linked_frames["test"][1]], ignore_index=True
    )
    combined_audit = _linked_audits(combined_final, combined_raw)

    raw_score_audit = _score_audit(raw)
    linked_raw_all = pd.concat(
        [linked_frames["development"][1], linked_frames["test"][1]], ignore_index=True
    )
    linked_score_audit = _score_audit(linked_raw_all)

    # Privacy flags across raw file and linked final records.
    flag1_all = raw[RAW_FLAG_COLUMNS[0]].astype(int)
    flag2_all = raw[RAW_FLAG_COLUMNS[1]].astype(int)
    raw_any = (flag1_all == 1) | (flag2_all == 1)
    privacy_flags = {
        "raw_file": {
            "flag_1_positive_n": int((flag1_all == 1).sum()),
            "flag_2_positive_n": int((flag2_all == 1).sum()),
            "both_flags_positive_n": int(((flag1_all == 1) & (flag2_all == 1)).sum()),
            "either_flag_positive_n": int(raw_any.sum()),
            "either_flag_positive_rate": round(float(raw_any.mean()), 6) if len(raw) else 0.0,
        },
        "linked_by_split": {
            split: audit_by_split[split]["privacy_flags"] for split in ("development", "test")
        },
        "linked_combined": combined_audit["privacy_flags"],
        "note": (
            "Counts are aggregate only. Flag presence is not proof that final released "
            "text contains PII; flagged and unlinked records are quarantined privately for review."
        ),
    }

    eligibility = _summarize_eligibility(all_ledger, config)

    if private_dir is not None:
        private_root = Path(private_dir)
        write_private_json(
            private_root / "linkage_private_ledger.json",
            {
                "schema_version": 1,
                "note": "Restricted per-record linkage evidence; contains identifiers, not essay text.",
                "records": all_ledger,
            },
        )
        quarantine_records = [
            row for row in all_ledger if row.get("preliminary_status") == "quarantined"
        ]
        write_private_json(
            private_root / "preliminary_quarantine_ledger.json",
            {
                "schema_version": 1,
                "note": (
                    "Preliminary quarantine list for manual review; not a final sampling exclusion list."
                ),
                "records": quarantine_records,
            },
        )

    summary: dict[str, Any] = {
        "linkage_audit_version": 1,
        "raw_file_overview": raw_overview,
        "linkage_by_split": linkage_by_split,
        "linkage_combined": {
            "final_rows": int(len(dataset.development) + len(dataset.test)),
            "linked_rows": int(
                linkage_by_split["development"]["linked_rows"]
                + linkage_by_split["test"]["linked_rows"]
            ),
            "missing_raw_link_rows": int(
                linkage_by_split["development"]["missing_raw_link_rows"]
                + linkage_by_split["test"]["missing_raw_link_rows"]
            ),
            "duplicate_identifier_match_rows": int(
                linkage_by_split["development"]["duplicate_identifier_match_rows"]
                + linkage_by_split["test"]["duplicate_identifier_match_rows"]
            ),
        },
        "text_correspondence": {
            split: audit_by_split[split]["text_correspondence"]
            for split in ("development", "test")
        },
        "average_vs_final": {
            split: audit_by_split[split]["average_vs_final"]
            for split in ("development", "test")
        },
        "overall_average_vs_final": {
            split: audit_by_split[split]["overall_average_vs_final"]
            for split in ("development", "test")
        },
        "agreement_row_counts": {
            split: {
                "rows_with_any_analytic_disagreement_n": audit_by_split[split][
                    "rows_with_any_analytic_disagreement_n"
                ],
                "rows_with_any_analytic_disagreement_rate": audit_by_split[split][
                    "rows_with_any_analytic_disagreement_rate"
                ],
                "rows_with_complete_six_criterion_agreement_n": audit_by_split[split][
                    "rows_with_complete_six_criterion_agreement_n"
                ],
                "rows_with_complete_six_criterion_agreement_rate": audit_by_split[split][
                    "rows_with_complete_six_criterion_agreement_rate"
                ],
                "rows_with_any_invalid_or_missing_analytic_rating_n": audit_by_split[split][
                    "rows_with_any_invalid_or_missing_analytic_rating_n"
                ],
            }
            for split in ("development", "test")
        },
        "rater_identities": {
            split: audit_by_split[split]["rater_identities"]
            for split in ("development", "test")
        },
        "invalid_or_missing_raw_ratings": {
            "all_raw_rows": raw_score_audit,
            "linked_raw_rows": linked_score_audit,
        },
        "privacy_flags": privacy_flags,
        "preliminary_eligibility": eligibility,
        "documentation_crosscheck": verify_documented_findings(
            {
                "raw_file_overview": raw_overview,
                "linkage_by_split": linkage_by_split,
                "text_correspondence": {
                    split: audit_by_split[split]["text_correspondence"]
                    for split in ("development", "test")
                },
                "average_vs_final": {
                    split: audit_by_split[split]["average_vs_final"]
                    for split in ("development", "test")
                },
                "privacy_flags": privacy_flags,
            }
        ),
        "private_details_written": private_dir is not None,
        "privacy_or_licensing_resolved": False,
        "human_reliability_benchmark_computed": False,
        "interpretation_notes": [
            "Linked raw ratings are not silently assumed equivalent to final published ratings; agreement and discrepancies are reported per criterion.",
            "Raw text correspondence is predominantly normalization-level or mismatched, not character-exact; provenance differences require review without assuming their cause.",
            "No final experimental human reliability benchmark (human-human QWK/MAE) was calculated in T01.",
            "Automated privacy flags do not establish whether final text contains identifying information; quarantined records require manual review and approval before any hosted processing.",
            "No essay text was uploaded to external services and no held-out evaluation sample was selected.",
        ],
    }
    return to_jsonable(summary)


# ---------------------------------------------------------------------------
# Human-readable public report
# ---------------------------------------------------------------------------


def _markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = [
        "| " + " | ".join(str(h) for h in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def format_linkage_report(summary: Mapping[str, Any]) -> str:
    """Aggregate-only public report; contains no raw text, IDs or per-ID flags."""
    overview = summary["raw_file_overview"]
    linkage = summary["linkage_by_split"]
    combined = summary["linkage_combined"]
    lines = [
        "# T01 Human-Rater Linkage and Privacy Audit (Public Aggregates)",
        "",
        "No essay text, per-record identifier, raw-rater text or per-ID privacy flag "
        "appears in this report. Detailed linkage and quarantine ledgers are written "
        "only to Git-ignored `results/private/`.",
        "",
        "## Raw rater file overview",
        "",
        _markdown_table(
            ["Metric", "Value"],
            [
                ["Raw rows", overview["raw_rows"]],
                ["Rows with missing raw identifier", overview["missing_identifier_rows"]],
                ["Rows with non-missing identifier", overview["non_missing_identifier_rows"]],
                ["Unique non-missing identifiers", overview["unique_non_missing_identifiers"]],
                ["Duplicate identifier values", overview["duplicate_identifier_values_n"]],
                ["Duplicate identifier rows", overview["duplicate_identifier_rows_n"]],
                ["Raw non-missing IDs absent from final split", overview["raw_non_missing_ids_not_in_final_n"]],
                ["Final IDs absent from raw (development / test)", f"{overview['final_ids_absent_from_raw_by_split']['development']} / {overview['final_ids_absent_from_raw_by_split']['test']}"],
            ],
        ),
        "",
        "## Identifier linkage by official split",
        "",
        _markdown_table(
            ["Split", "Final rows", "Linked", "Missing raw link", "Linkage rate"],
            [
                [
                    split,
                    linkage[split]["final_rows"],
                    linkage[split]["linked_rows"],
                    linkage[split]["missing_raw_link_rows"],
                    f"{linkage[split]['linkage_rate']:.4%}",
                ]
                for split in ("development", "test")
            ]
            + [
                [
                    "combined",
                    combined["final_rows"],
                    combined["linked_rows"],
                    combined["missing_raw_link_rows"],
                    f"{combined['linked_rows'] / combined['final_rows']:.4%}",
                ]
            ],
        ),
        "",
        "## Exact vs normalized text correspondence among linked records",
        "",
        _markdown_table(
            ["Split", "Linked", "Exact", "Normalized only", "Mismatch", "Exact rate", "Exact+normalized rate"],
            [
                [
                    split,
                    summary["text_correspondence"][split]["linked_rows"] if "linked_rows" in summary["text_correspondence"][split] else linkage[split]["linked_rows"],
                    summary["text_correspondence"][split]["exact_n"],
                    summary["text_correspondence"][split]["normalized_only_n"],
                    summary["text_correspondence"][split]["mismatch_n"],
                    f"{summary['text_correspondence'][split]['exact_rate']:.2%}",
                    f"{summary['text_correspondence'][split]['normalized_or_exact_rate']:.2%}",
                ]
                for split in ("development", "test")
            ],
        ),
        "",
        "Normalization is lowercase + strip + collapse whitespace runs only; it does not "
        "alter spelling, punctuation or word order. Non-exact correspondence is flagged "
        "for provenance review and is not assumed to be an error or a rater stage.",
        "",
        "## Individual raw average vs final released label",
        "",
    ]
    for split in ("development", "test"):
        lines.append(f"### {split.capitalize()}")
        lines.append("")
        rows = []
        for criterion in CRITERIA:
            entry = summary["average_vs_final"][split][criterion]
            rows.append(
                [
                    criterion,
                    entry["comparable_valid_rows"],
                    entry["equal_n"],
                    entry["different_n"],
                    f"{entry['agreement_rate']:.4%}",
                    f"{entry['mean_abs_difference']:.4f}",
                    f"{entry['max_abs_difference']:.2f}",
                ]
            )
        lines.append(
            _markdown_table(
                [
                    "Criterion",
                    "Comparable valid n",
                    "Equal n",
                    "Different n",
                    "Agreement rate",
                    "Mean |diff|",
                    "Max |diff|",
                ],
                rows,
            )
        )
        lines.append("")
    lines.extend(
        [
            "Raw average = arithmetic mean of the two individual raters on the same ID; "
            "comparison uses only records where both individual ratings are on the valid grid. "
            "It is a descriptive linkage check, not a human reliability benchmark.",
            "",
            "## Invalid or missing raw individual ratings",
            "",
            _markdown_table(
                ["Scope", "Rows", "Any invalid analytic rating", "Any missing analytic rating", "Any invalid or missing"],
                [
                    [
                        "all raw rows",
                        summary["invalid_or_missing_raw_ratings"]["all_raw_rows"]["rows"],
                        summary["invalid_or_missing_raw_ratings"]["all_raw_rows"]["rows_with_any_invalid_analytic_rating_n"],
                        summary["invalid_or_missing_raw_ratings"]["all_raw_rows"]["rows_with_any_missing_analytic_rating_n"],
                        summary["invalid_or_missing_raw_ratings"]["all_raw_rows"]["rows_with_any_invalid_or_missing_analytic_rating_n"],
                    ],
                    [
                        "linked raw rows",
                        summary["invalid_or_missing_raw_ratings"]["linked_raw_rows"]["rows"],
                        summary["invalid_or_missing_raw_ratings"]["linked_raw_rows"]["rows_with_any_invalid_analytic_rating_n"],
                        summary["invalid_or_missing_raw_ratings"]["linked_raw_rows"]["rows_with_any_missing_analytic_rating_n"],
                        summary["invalid_or_missing_raw_ratings"]["linked_raw_rows"]["rows_with_any_invalid_or_missing_analytic_rating_n"],
                    ],
                ],
            ),
            "",
            "Full per-column raw rating counts are in `results/linkage/linkage_summary.json`.",
            "",
            "## Existing identifying-information flags (aggregate counts only)",
            "",
            _markdown_table(
                ["Scope", "Flag 1 positive", "Flag 2 positive", "Both positive", "Either positive"],
                [
                    [
                        "all raw rows",
                        summary["privacy_flags"]["raw_file"]["flag_1_positive_n"],
                        summary["privacy_flags"]["raw_file"]["flag_2_positive_n"],
                        summary["privacy_flags"]["raw_file"]["both_flags_positive_n"],
                        summary["privacy_flags"]["raw_file"]["either_flag_positive_n"],
                    ],
                    [
                        "linked development",
                        summary["privacy_flags"]["linked_by_split"]["development"]["flag_1_positive_n"],
                        summary["privacy_flags"]["linked_by_split"]["development"]["flag_2_positive_n"],
                        summary["privacy_flags"]["linked_by_split"]["development"]["both_flags_positive_n"],
                        summary["privacy_flags"]["linked_by_split"]["development"]["either_flag_positive_n"],
                    ],
                    [
                        "linked test",
                        summary["privacy_flags"]["linked_by_split"]["test"]["flag_1_positive_n"],
                        summary["privacy_flags"]["linked_by_split"]["test"]["flag_2_positive_n"],
                        summary["privacy_flags"]["linked_by_split"]["test"]["both_flags_positive_n"],
                        summary["privacy_flags"]["linked_by_split"]["test"]["either_flag_positive_n"],
                    ],
                ],
            ),
            "",
            "Flag presence is not proof that final released text contains identifying information. "
            "Flagged records are quarantined in the private ledger for manual review; no final "
            "privacy, licensing or external-processing determination is claimed.",
            "",
            "## Preliminary eligibility audit",
            "",
            _markdown_table(
                [
                    "Split",
                    "Final rows",
                    "Quarantined",
                    "Review required (not quarantined)",
                    "Preliminary clean",
                    "Not quarantined",
                    "Any review flag",
                ],
                [
                    [
                        split,
                        summary["preliminary_eligibility"]["per_split"][split]["final_rows"],
                        summary["preliminary_eligibility"]["per_split"][split]["quarantined_records_n"],
                        summary["preliminary_eligibility"]["per_split"][split]["review_required_records_n"],
                        summary["preliminary_eligibility"]["per_split"][split]["preliminary_clean_records_n"],
                        summary["preliminary_eligibility"]["per_split"][split]["preliminary_not_quarantined_records_n"],
                        summary["preliminary_eligibility"]["per_split"][split]["records_with_any_review_flag_n"],
                    ]
                    for split in ("development", "test")
                ],
            ),
            "",
            "Quarantine reason counts (non-exclusive):",
            "",
            _markdown_table(
                ["Split", "Privacy flag", "Missing raw link", "Duplicate raw ID", "Invalid/missing raw rating"],
                [
                    [
                        split,
                        summary["preliminary_eligibility"]["per_split"][split]["quarantine_reason_counts"]["privacy_flag_positive"],
                        summary["preliminary_eligibility"]["per_split"][split]["quarantine_reason_counts"]["missing_raw_link"],
                        summary["preliminary_eligibility"]["per_split"][split]["quarantine_reason_counts"]["duplicate_raw_identifier"],
                        summary["preliminary_eligibility"]["per_split"][split]["quarantine_reason_counts"]["invalid_or_missing_raw_rating"],
                    ]
                    for split in ("development", "test")
                ],
            ),
            "",
            "Review flag reason counts (non-exclusive across all final records; a record may be quarantined and also carry provenance review flags):",
            "",
            _markdown_table(
                ["Split", "Raw text not exact", "Raw average disagrees with final label"],
                [
                    [
                        split,
                        summary["preliminary_eligibility"]["per_split"][split]["review_reason_counts"]["raw_text_not_exact"],
                        summary["preliminary_eligibility"]["per_split"][split]["review_reason_counts"]["raw_average_disagrees_with_final_label"],
                    ]
                    for split in ("development", "test")
                ],
            ),
            "",
            "## Verification against existing documentation (docs/04_Dataset_Audit_and_EDA.md)",
            "",
            _markdown_table(
                ["Finding", "Documented", "Observed", "Matches"],
                [
                    [
                        check["finding"],
                        check["documented_value"],
                        check["observed_value"],
                        "yes" if check["matches"] else "NO",
                    ]
                    for check in summary["documentation_crosscheck"]["checks"]
                ],
            ),
            "",
            f"All documented linkage checks matched: **{summary['documentation_crosscheck']['all_checks_matched']}**.",
            "",
            "## Scope and limitations",
            "",
            "- No final experimental human reliability benchmark (human-human QWK/MAE) was calculated.",
            "- Automated linkage audits do not establish why raw/final texts differ or which rating stage is represented.",
            "- Preliminary quarantine is not a final sampling exclusion list; final eligibility rules and held-out manifest remain unfrozen.",
            "- Privacy, licensing and hosted-processing authorization remain unresolved by automated checks alone.",
            "",
        ]
    )
    return "\n".join(lines)
