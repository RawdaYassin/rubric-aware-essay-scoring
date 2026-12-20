"""Unit tests for human-rater linkage, privacy flags and eligibility auditing."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from aes.data.linkage import audit_linkage, format_linkage_report
from aes.data.privacy import (
    PrivacyViolationError,
    private_output_path,
    write_private_json,
    write_public_json,
)
from aes.data.schema import CRITERIA
from aes.config import get_paths
from conftest import SyntheticCorpus, make_raw_row


def _default_audit(synthetic_corpus: SyntheticCorpus, tmp_path: Path):
    dataset = synthetic_corpus.load()
    private_dir = tmp_path / "results" / "private" / "audit"
    summary = audit_linkage(dataset, private_dir=private_dir)
    return dataset, summary, private_dir


def test_linkage_counts_and_text_correspondence(
    synthetic_corpus: SyntheticCorpus, tmp_path: Path
) -> None:
    dataset, summary, _ = _default_audit(synthetic_corpus, tmp_path)
    overview = summary["raw_file_overview"]
    assert overview["raw_rows"] == 10
    assert overview["missing_identifier_rows"] == 1
    assert overview["non_missing_identifier_rows"] == 9
    assert overview["unique_non_missing_identifiers"] == 9
    assert overview["duplicate_identifier_values_n"] == 0
    assert overview["duplicate_identifier_rows_n"] == 0
    assert overview["raw_non_missing_ids_not_in_final_n"] == 0
    assert overview["final_ids_absent_from_raw_n"] == 1
    assert overview["final_ids_absent_from_raw_by_split"] == {
        "development": 1,
        "test": 0,
    }

    linkage = summary["linkage_by_split"]
    assert linkage["development"]["final_rows"] == 6
    assert linkage["development"]["linked_rows"] == 5
    assert linkage["development"]["missing_raw_link_rows"] == 1
    assert linkage["test"]["final_rows"] == 4
    assert linkage["test"]["linked_rows"] == 4
    assert linkage["test"]["missing_raw_link_rows"] == 0
    assert linkage["test"]["linkage_rate"] == 1.0
    assert summary["linkage_combined"]["linked_rows"] == 9
    assert summary["linkage_combined"]["missing_raw_link_rows"] == 1

    correspondence = summary["text_correspondence"]
    assert correspondence["development"]["exact_n"] == 5
    assert correspondence["development"]["normalized_only_n"] == 0
    assert correspondence["development"]["mismatch_n"] == 0
    assert correspondence["test"]["exact_n"] == 2
    assert correspondence["test"]["normalized_only_n"] == 1
    assert correspondence["test"]["mismatch_n"] == 1
    assert correspondence["test"]["exact_rate"] == pytest.approx(0.5)
    assert correspondence["test"]["normalized_or_exact_n"] == 3


def test_raw_averages_vs_final_and_invalid_ratings(
    synthetic_corpus: SyntheticCorpus, tmp_path: Path
) -> None:
    _, summary, _ = _default_audit(synthetic_corpus, tmp_path)
    dev = summary["average_vs_final"]["development"]
    test = summary["average_vs_final"]["test"]
    for criterion in CRITERIA:
        assert dev[criterion]["comparable_valid_rows"] == 5
        assert dev[criterion]["equal_n"] == 5
        assert dev[criterion]["different_n"] == 0

    cohesion = test["Cohesion"]
    assert cohesion["valid_rater_1_n"] == 3
    assert cohesion["valid_rater_2_n"] == 4
    assert cohesion["comparable_valid_rows"] == 3
    assert cohesion["equal_n"] == 2
    assert cohesion["different_n"] == 1
    assert cohesion["max_abs_difference"] == pytest.approx(1.0)
    for criterion in CRITERIA:
        if criterion == "Cohesion":
            continue
        assert test[criterion]["comparable_valid_rows"] == 4
        assert test[criterion]["equal_n"] == 4
    assert test["Cohesion"]["arithmetic_mean_equals_final_out_of_linked_n"] == 4

    invalid = summary["invalid_or_missing_raw_ratings"]
    assert invalid["all_raw_rows"]["rows"] == 10
    assert invalid["all_raw_rows"]["rows_with_any_invalid_analytic_rating_n"] == 1
    assert invalid["all_raw_rows"]["rows_with_any_missing_analytic_rating_n"] == 0
    assert invalid["all_raw_rows"]["per_column"]["Cohesion_1"]["invalid_n"] == 1
    assert invalid["all_raw_rows"]["per_column"]["Cohesion_2"]["invalid_n"] == 0
    assert invalid["linked_raw_rows"]["rows"] == 9
    assert invalid["linked_raw_rows"]["rows_with_any_invalid_analytic_rating_n"] == 1


def test_privacy_flags_and_preliminary_eligibility(
    synthetic_corpus: SyntheticCorpus, tmp_path: Path
) -> None:
    _, summary, private_dir = _default_audit(synthetic_corpus, tmp_path)
    flags = summary["privacy_flags"]
    expected = {
        "flag_1_positive_n": 1,
        "flag_2_positive_n": 2,
        "both_flags_positive_n": 1,
        "either_flag_positive_n": 2,
    }
    assert flags["raw_file"] == {
        **expected,
        "either_flag_positive_rate": pytest.approx(0.2),
    }
    for key, value in expected.items():
        assert flags["linked_by_split"]["test"][key] == value
        assert flags["linked_by_split"]["development"][key] == 0
        assert flags["linked_combined"][key] == value
    assert flags["linked_by_split"]["test"]["either_flag_positive_rate"] == pytest.approx(0.5)

    eligibility = summary["preliminary_eligibility"]
    dev = eligibility["per_split"]["development"]
    test = eligibility["per_split"]["test"]
    combined = eligibility["combined"]
    assert dev["quarantined_records_n"] == 1
    assert dev["quarantine_reason_counts"]["missing_raw_link"] == 1
    assert dev["review_required_records_n"] == 0
    assert dev["preliminary_clean_records_n"] == 5
    assert dev["preliminary_not_quarantined_records_n"] == 5

    assert test["quarantined_records_n"] == 3
    assert test["quarantine_reason_counts"] == {
        "privacy_flag_positive": 2,
        "missing_raw_link": 0,
        "duplicate_raw_identifier": 0,
        "invalid_or_missing_raw_rating": 1,
    }
    assert test["review_required_records_n"] == 1
    assert test["records_with_any_review_flag_n"] == 2
    assert test["review_reason_counts"]["raw_text_not_exact"] == 2
    assert test["review_reason_counts"]["raw_average_disagrees_with_final_label"] == 1
    assert test["preliminary_clean_records_n"] == 0
    assert test["preliminary_not_quarantined_records_n"] == 1

    assert combined["final_rows"] == 10
    assert combined["quarantined_records_n"] == 4
    assert combined["review_required_records_n"] == 1
    assert combined["preliminary_clean_records_n"] == 5
    assert combined["preliminary_not_quarantined_records_n"] == 6

    # Private ledgers contain restricted identifiers/flags and never essay text.
    ledger = json.loads((private_dir / "linkage_private_ledger.json").read_text())
    quarantine = json.loads(
        (private_dir / "preliminary_quarantine_ledger.json").read_text()
    )
    assert len(ledger["records"]) == 10
    assert len(quarantine["records"]) == 4
    assert all(row["preliminary_status"] == "quarantined" for row in quarantine["records"])
    for record in ledger["records"]:
        assert "full_text" not in record
        assert "Text" not in record
        assert "raw_text" not in record
    assert summary["human_reliability_benchmark_computed"] is False
    assert summary["privacy_or_licensing_resolved"] is False


def test_public_linkage_summary_and_report_are_aggregate_only(
    synthetic_corpus: SyntheticCorpus, tmp_path: Path
) -> None:
    dataset, summary, _ = _default_audit(synthetic_corpus, tmp_path)
    public_path = tmp_path / "public_linkage.json"
    write_public_json(public_path, summary)
    serialized = public_path.read_text(encoding="utf-8")
    report = format_linkage_report(summary)

    for row in dataset.development.to_dict(orient="records") + dataset.test.to_dict(
        orient="records"
    ):
        assert row["full_text"] not in serialized
        assert row["full_text"] not in report
        assert row["text_id_kaggle"] not in serialized
        assert row["text_id_kaggle"] not in report
    for raw_value in dataset.raw["Text"].astype(str):
        assert raw_value not in serialized
        assert raw_value not in report
    assert "privacy_flag_1" not in serialized
    assert "Identifying_Info_1" not in serialized
    assert "No final experimental human reliability benchmark" in report
    checks = summary["documentation_crosscheck"]
    assert checks["all_checks_matched"] is False
    assert len(checks["checks"]) >= 15
    assert all({"finding", "documented_value", "observed_value", "matches"} <= set(c) for c in checks["checks"])


def test_duplicate_raw_identifier_is_quarantined(
    synthetic_corpus: SyntheticCorpus, tmp_path: Path
) -> None:
    duplicate = dict(synthetic_corpus.raw_rows[5])
    duplicate["Filename"] = "duplicate-raw-row"
    raw_rows = list(synthetic_corpus.raw_rows) + [duplicate]
    synthetic_corpus.build(raw_rows=raw_rows)
    dataset = synthetic_corpus.load()
    summary = audit_linkage(dataset, private_dir=tmp_path / "private")
    overview = summary["raw_file_overview"]
    assert overview["duplicate_identifier_values_n"] == 1
    assert overview["duplicate_identifier_rows_n"] == 2
    assert overview["duplicate_identifier_extra_rows_n"] == 1
    assert summary["linkage_by_split"]["test"]["duplicate_identifier_match_rows"] == 1
    assert summary["linkage_by_split"]["test"]["linked_rows"] == 3
    test_eligibility = summary["preliminary_eligibility"]["per_split"]["test"]
    assert test_eligibility["quarantine_reason_counts"]["duplicate_raw_identifier"] == 1
    private_ledger = json.loads(
        (tmp_path / "private" / "linkage_private_ledger.json").read_text()
    )
    statuses = [row["linkage_status"] for row in private_ledger["records"]]
    assert "duplicate_raw_identifier" in statuses


def test_missing_raw_rating_is_reported_and_quarantined(
    synthetic_corpus: SyntheticCorpus, tmp_path: Path
) -> None:
    raw_rows = [dict(row) for row in synthetic_corpus.raw_rows]
    # TEST-003 is row index 7 (5 linked dev + TEST-001 + TEST-002 then TEST-003).
    target = next(
        row for row in raw_rows if row["text_id_kaggle"] == "TEST-003"
    )
    target["Syntax_1"] = ""
    synthetic_corpus.build(raw_rows=raw_rows)
    dataset = synthetic_corpus.load()
    summary = audit_linkage(dataset)
    invalid = summary["invalid_or_missing_raw_ratings"]
    assert invalid["all_raw_rows"]["rows_with_any_missing_analytic_rating_n"] == 1
    assert invalid["all_raw_rows"]["per_column"]["Syntax_1"]["missing_n"] == 1
    test_eligibility = summary["preliminary_eligibility"]["per_split"]["test"]
    assert test_eligibility["quarantine_reason_counts"]["invalid_or_missing_raw_rating"] == 2
    assert test_eligibility["quarantined_records_n"] == 4


def test_private_output_controls_and_public_guard(tmp_path: Path) -> None:
    paths = get_paths(root=tmp_path, results_dir=tmp_path / "results")
    private_path = private_output_path(paths, "audit", "ledger.json")
    assert private_path == tmp_path / "results" / "private" / "audit" / "ledger.json"
    write_private_json(private_path, {"text_id_kaggle": "x", "privacy_flag_1": 1})
    assert private_path.is_file()
    with pytest.raises(PrivacyViolationError):
        private_output_path(paths, "..", "private", "..", "public.json")
    for payload in (
        {"privacy_flag_2": 1},
        {"Identifying_Info_1": 1},
        {"Rater_1": "rater_1"},
        {"full_text": "x"},
    ):
        with pytest.raises(PrivacyViolationError):
            write_public_json(tmp_path / "public.json", payload)
