#!/usr/bin/env python3
"""Local-only eligibility proposal from previously generated private T01 ledgers.

Rules
-----
``strict_preliminary_clean``
    Prior conservative rule: only records marked ``preliminary_clean``. It
    requires exact raw-rater text correspondence, raw-average agreement with
    the final label, valid individual raw ratings and no privacy flag. This is
    the rule retained for the development pilot and for human-reliability
    linkage.
``main_scoring``
    Revised main-evaluation rule: use official final-split essays and labels.
    Exclude preliminary quarantine reasons (privacy flags, missing/duplicate
    raw links, invalid/missing raw ratings) and near-duplicate candidates.
    Exact raw-rater text correspondence and raw-average label agreement are
    *not* required for main scoring.

The private output is a bare JSON list of candidate IDs and must stay under
``results/private/``. The optional public summary contains aggregate counts
only, with no essay IDs, text or per-record flags.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aes.data.privacy import write_private_json, write_public_json

RULE_DEFINITIONS = {
    "strict_preliminary_clean": (
        "Only preliminary_clean records (linked, exact raw text, raw averages agree "
        "with final labels, valid raw ratings, no privacy flag), excluding near-duplicate "
        "candidates. Retained for development pilot and human-reliability linkage."
    ),
    "main_scoring": (
        "Official final-split essays and labels; exclude preliminary quarantine reasons "
        "(privacy flag, missing/duplicate raw link, invalid/missing raw rating) and "
        "near-duplicate candidates. Exact raw text correspondence and raw-average label "
        "agreement are not required."
    ),
}


def _load_records(path: Path) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    records = payload.get("records")
    if not isinstance(records, list):
        raise ValueError(f"{path} does not contain a records list")
    return records


def _load_near_duplicates(path: Path) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    pairs = payload.get("near_duplicate_candidates")
    if not isinstance(pairs, list):
        raise ValueError(f"{path} does not contain near_duplicate_candidates")
    return pairs


def _near_duplicate_ids(pairs: list[dict], scope: str) -> set[str]:
    key = "development_id" if scope == "development" else "test_id"
    return {str(row[key]) for row in pairs if row.get(key) is not None}


def _record_id(record: dict) -> str:
    return str(record["text_id_kaggle"])


def _is_strict(record: dict) -> bool:
    return record.get("preliminary_status") == "preliminary_clean"


def _is_main_scoring(record: dict) -> bool:
    return (
        record.get("preliminary_status") != "quarantined"
        and not record.get("quarantine_reasons")
    )


def _select(records: list[dict], near_ids: set[str], rule: str) -> list[dict]:
    predicate = _is_main_scoring if rule == "main_scoring" else _is_strict
    return [
        record
        for record in records
        if predicate(record) and _record_id(record) not in near_ids
    ]


def _build_summary(
    *,
    scope: str,
    rule: str,
    records: list[dict],
    pairs: list[dict],
    ledger_path: Path,
    near_duplicates_path: Path,
) -> dict:
    split_records = [record for record in records if record.get("split") == scope]
    near_ids = _near_duplicate_ids(pairs, scope)
    selected = _select(split_records, near_ids, rule)
    quarantined = [
        record
        for record in split_records
        if record.get("preliminary_status") == "quarantined"
        or record.get("quarantine_reasons")
    ]
    quarantine_reason_counts: Counter[str] = Counter()
    for record in quarantined:
        for reason in record.get("quarantine_reasons") or []:
            quarantine_reason_counts[str(reason)] += 1
    review_reason_counts: Counter[str] = Counter()
    for record in selected:
        for reason in record.get("review_reasons") or []:
            review_reason_counts[str(reason)] += 1
    strict_pool = [
        record
        for record in split_records
        if _is_strict(record) and _record_id(record) not in near_ids
    ]
    quarantined_ids = {_record_id(record) for record in quarantined}
    exclusion_reason_counts = {
        "privacy_flag_positive": int(quarantine_reason_counts["privacy_flag_positive"]),
        "missing_raw_link": int(quarantine_reason_counts["missing_raw_link"]),
        "duplicate_raw_identifier": int(
            quarantine_reason_counts["duplicate_raw_identifier"]
        ),
        "invalid_or_missing_raw_rating": int(
            quarantine_reason_counts["invalid_or_missing_raw_rating"]
        ),
        "near_duplicate_candidate": len(near_ids),
    }
    return {
        "schema_version": "aes.heldout_eligibility_proposal.v1",
        "scope": scope,
        "rule": rule,
        "rule_definition": RULE_DEFINITIONS[rule],
        "final_split_records_n": len(split_records),
        "eligible_records_n": len(selected),
        "excluded_records_n": len(split_records) - len(selected),
        "exclusion_reason_counts_nonexclusive": exclusion_reason_counts,
        "quarantined_records_n": len(quarantined),
        "near_duplicate_candidate_records_n": len(near_ids),
        "near_duplicate_additional_exclusions_n": len(near_ids - quarantined_ids),
        "review_flags_retained_counts_nonexclusive": {
            "raw_text_not_exact": int(review_reason_counts["raw_text_not_exact"]),
            "raw_average_disagrees_with_final_label": int(
                review_reason_counts["raw_average_disagrees_with_final_label"]
            ),
        },
        "strict_human_reliability_pool_n": len(strict_pool),
        "source_ledger_sha256": hashlib.sha256(ledger_path.read_bytes()).hexdigest(),
        "near_duplicates_sha256": hashlib.sha256(
            near_duplicates_path.read_bytes()
        ).hexdigest(),
        "candidate_review_required": True,
        "authorization_granted": False,
        "final_sample_selected": False,
        "test_packet_generated": False,
        "contains_essay_ids": False,
        "contains_essay_text": False,
        "note": (
            "Preliminary eligibility only. IDs stay in the private candidate list; "
            "the final sample, packet and held-out execution remain unauthorized "
            "until the development pilot is complete and reviewed."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=("development", "test"), required=True)
    parser.add_argument(
        "--rule",
        choices=tuple(RULE_DEFINITIONS),
        default="strict_preliminary_clean",
        help="Eligibility rule; use main_scoring for the held-out main evaluation.",
    )
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--near-duplicates", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--summary-output",
        type=Path,
        help="Optional public aggregate summary path (no IDs or text).",
    )
    args = parser.parse_args()

    if "private" not in args.output.resolve().parts:
        parser.error("Candidate ID output must be in a private directory")
    if args.summary_output is not None and "private" in args.summary_output.resolve().parts:
        parser.error("Public summary output must not be in a private directory")

    records = _load_records(args.ledger)
    pairs = _load_near_duplicates(args.near_duplicates)
    near_ids = _near_duplicate_ids(pairs, args.scope)
    selected = _select(
        [record for record in records if record.get("split") == args.scope],
        near_ids,
        args.rule,
    )
    ids = sorted({_record_id(record) for record in selected})
    write_private_json(args.output, ids)

    summary = _build_summary(
        scope=args.scope,
        rule=args.rule,
        records=records,
        pairs=pairs,
        ledger_path=args.ledger,
        near_duplicates_path=args.near_duplicates,
    )
    summary["candidate_list_sha256"] = hashlib.sha256(args.output.read_bytes()).hexdigest()
    if args.summary_output is not None:
        write_public_json(args.summary_output, summary)

    print(
        json.dumps(
            {
                "scope": summary["scope"],
                "rule": summary["rule"],
                "eligible_records_n": summary["eligible_records_n"],
                "excluded_records_n": summary["excluded_records_n"],
                "exclusion_reason_counts_nonexclusive": summary[
                    "exclusion_reason_counts_nonexclusive"
                ],
                "strict_human_reliability_pool_n": summary[
                    "strict_human_reliability_pool_n"
                ],
                "candidate_review_required": True,
                "authorization_granted": False,
                "final_sample_selected": False,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
