"""Local-corpus integration tests against the real ELLIPSE dataset.

These tests are excluded from the default unit-test selection and run only
with `pytest -m integration` (or `make test-integration`). They verify actual
hashes, counts, documented audit findings, privacy separation and the absence
of a frozen held-out sample. Assertions never print essay text, IDs or flags.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

import pandas as pd
import pytest

from aes.config import get_paths, load_audit_config, load_protocol
from aes.data.eda import compute_eda, generate_eda
from aes.data.linkage import audit_linkage, format_linkage_report
from aes.data.loader import load_ellipse
from aes.data.privacy import PUBLIC_FORBIDDEN_KEYS
from aes.data.quality import audit_quality, format_audit_report
from aes.data.sampling import (
    add_proficiency_stratum,
    build_sample_manifest,
    verify_manifest,
)
from aes.data.schema import (
    CRITERIA,
    ID_COLUMN,
    LABEL_COLUMNS,
    RAW_ID_COLUMN,
    RAW_TEXT_COLUMN,
    REQUIRED_FINAL_COLUMNS,
    REQUIRED_RAW_COLUMNS,
    SCORE_GRID,
    TEXT_COLUMN,
    text_content_sha256,
)

pytestmark = pytest.mark.integration

PATHS = get_paths()
EXPECTED_FILE_SHA256 = {
    "development": "782344e99668a3ff508d7410c0eb6e36da70f3b28f81c96e367f1ca04924b06c",
    "test": "7e990c6392a9df9554d15bdd22f0b568d19095cd6676ad39cb1eaa69c977ed7a",
    "raw_raters": "6972b8a960fc9f1986046aacef18792438bf90326ec55a89272932453e2f519b",
}
EXPECTED_TEXT_SHA256 = {
    "development": "4a2f83845b6bbd5d3b47a0c8ab770baf1c1a687d209d22b1f4bb2fea0a3fda49",
    "test": "ac73374d02dd6998df72c6fa2abd63ce9badd5681e51a40f67fd7af36a3788b1",
    "raw_raters": "c9990cbe35aecc6b01639ac2dec233d9f112188a9c0e903ef5e30ad283b6a879",
}


def _corpus_available() -> bool:
    return PATHS.corpus_dir.is_dir() and PATHS.data_manifest.is_file()


requires_corpus = pytest.mark.skipif(
    not _corpus_available(), reason="local ELLIPSE corpus is not present"
)


@pytest.fixture(scope="module")
def real_dataset():
    if not _corpus_available():
        pytest.skip("local ELLIPSE corpus is not present")
    return load_ellipse(
        corpus_dir=PATHS.corpus_dir,
        manifest_path=PATHS.data_manifest,
        include_raw=True,
        validate_hashes=True,
    )


def _scan_public_payload_for_leaks(payload_text: str, dataset) -> None:
    all_ids = set(dataset.development[ID_COLUMN]).union(set(dataset.test[ID_COLUMN]))
    hex_id_pattern = re.compile(r"\b[0-9A-F]{12}\b")
    found_ids = set(hex_id_pattern.findall(payload_text)).intersection(all_ids)
    assert not found_ids, "Public payload contains an essay identifier"
    for split in ("development", "test"):
        for text in dataset.split(split)[TEXT_COLUMN]:
            assert text not in payload_text, "Public payload contains essay text"


def _assert_no_forbidden_json_keys(value, path: str = "$") -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            assert key not in PUBLIC_FORBIDDEN_KEYS, f"Forbidden public JSON key at {path}.{key}"
            _assert_no_forbidden_json_keys(item, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _assert_no_forbidden_json_keys(item, f"{path}[{index}]")


@requires_corpus
def test_verified_hashes_counts_text_hashes_and_schema(real_dataset) -> None:
    dataset = real_dataset
    assert len(dataset.development) == 3911
    assert len(dataset.test) == 2571
    assert len(dataset.development) + len(dataset.test) == 6482
    assert dataset.raw is not None and len(dataset.raw) == 8890
    assert list(dataset.development.columns) == list(REQUIRED_FINAL_COLUMNS)
    assert list(dataset.test.columns) == list(REQUIRED_FINAL_COLUMNS)
    assert list(dataset.raw.columns) == list(REQUIRED_RAW_COLUMNS)
    assert dataset.development.shape == (3911, 26)
    assert dataset.test.shape == (2571, 26)
    assert dataset.raw.shape == (8890, 21)

    for key in ("development", "test", "raw_raters"):
        file_info = dataset.manifest["files"][key]
        path = dataset.source_paths[key]
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == EXPECTED_FILE_SHA256[key]
        assert file_info["sha256"] == EXPECTED_FILE_SHA256[key]
        assert file_info["text_content_sha256"] == EXPECTED_TEXT_SHA256[key]

    assert dataset.manifest["official_counts"] == {
        "development": 3911,
        "test": 2571,
        "total": 6482,
    }
    assert all(dataset.development["set"] == "train")
    assert all(dataset.test["set"] == "test")
    assert all(dataset.development["task"] == "Independent")
    assert all(dataset.test["task"] == "Independent")

    # Independent csv-module check confirms pandas preserved exact text bytes.
    for key, split, text_column in (
        ("development", dataset.development, "full_text"),
        ("test", dataset.test, "full_text"),
        ("raw_raters", dataset.raw, "Text"),
    ):
        with Path(dataset.source_paths[key]).open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            csv_texts = [row[text_column] for row in reader]
        frame_texts = split[text_column].astype(str).tolist()
        assert csv_texts == frame_texts
        assert text_content_sha256(csv_texts) == EXPECTED_TEXT_SHA256[key]

    dev_ids = set(dataset.development[ID_COLUMN])
    test_ids = set(dataset.test[ID_COLUMN])
    assert len(dev_ids) == 3911 and len(test_ids) == 2571
    assert dev_ids.isdisjoint(test_ids)

    raw_ids = dataset.raw[RAW_ID_COLUMN].astype(str).str.strip()
    non_missing = raw_ids[raw_ids.ne("")]
    assert int(raw_ids.eq("").sum()) == 2408
    assert len(non_missing) == 6482
    assert non_missing.nunique() == 6482
    assert len(set(non_missing) - (dev_ids | test_ids)) == 14
    assert len(dev_ids - set(non_missing)) == 14
    assert len(test_ids - set(non_missing)) == 0

    # Score grid, prompt counts and missingness facts.
    for split_name, frame in (
        ("development", dataset.development),
        ("test", dataset.test),
    ):
        for column in [*LABEL_COLUMNS]:
            assert set(frame[column].tolist()).issubset(set(SCORE_GRID))
        assert frame["prompt"].nunique() == 44
        assert frame["gender"].notna().all()
        assert frame["grade"].notna().all()
        assert frame["race_ethnicity"].notna().all()
        assert int(frame["SES"].astype(str).str.strip().eq("").sum()) == (
            0 if split_name == "development" else 1
        )
    assert int(dataset.development["prompt"].value_counts().min()) == 19
    assert int(dataset.development["prompt"].value_counts().max()) == 297
    assert int(dataset.test["prompt"].value_counts().min()) == 3
    assert int(dataset.test["prompt"].value_counts().max()) == 192


@requires_corpus
def test_quality_audit_matches_documented_findings_and_stays_public_safe(
    real_dataset, tmp_path: Path
) -> None:
    private_dir = tmp_path / "results" / "private" / "audit"
    summary = audit_quality(real_dataset, private_dir=private_dir)
    assert summary["dimensions"]["development"]["rows"] == 3911
    assert summary["dimensions"]["test"]["rows"] == 2571
    assert summary["dimensions"]["total_essays"] == 6482
    assert summary["dimensions"]["development"]["columns"] == 26
    assert summary["dimensions"]["test"]["columns"] == 26

    duplicates = summary["duplicates_and_overlap"]
    for key in ("identifiers", "exact_essay_text", "normalized_essay_text"):
        for scope in ("development", "test"):
            assert duplicates[key][scope]["duplicate_groups"] == 0
            assert duplicates[key][scope]["duplicate_pairs"] == 0
        assert duplicates[key]["cross_partition"]["shared_values"] == 0
        assert duplicates[key]["cross_partition"]["cross_partition_pairs"] == 0

    for split_name in ("development", "test"):
        for column in [*CRITERIA, "Overall"]:
            assert summary["score_ranges"][split_name][column]["valid_grid"] is True
            assert summary["score_distributions"][split_name][column]["invalid_grid_count"] == 0
        assert summary["prompt_distributions"][split_name]["unique_prompts"] == 44
        missing = {row["column"]: row["missing_n"] for row in summary["missing_values"][split_name]}
        if split_name == "development":
            assert all(count == 0 for count in missing.values())
        else:
            assert missing["SES"] == 1
            assert sum(missing.values()) == 1

    assert summary["prompt_distributions"]["development"]["min_prompt_count"] == 19
    assert summary["prompt_distributions"]["development"]["max_prompt_count"] == 297
    assert summary["prompt_distributions"]["test"]["min_prompt_count"] == 3
    assert summary["prompt_distributions"]["test"]["max_prompt_count"] == 192
    assert summary["essay_lengths"]["development"]["characters"]["min"] == 82.0
    assert summary["essay_lengths"]["development"]["characters"]["max"] == 6044.0
    assert summary["essay_lengths"]["test"]["characters"]["min"] == 155.0
    assert summary["essay_lengths"]["test"]["characters"]["max"] == 6024.0

    near = summary["near_duplicates"]
    assert near["candidate_pairs_flagged"] == 0
    assert near["essays_involved_development"] == 0
    assert near["essays_involved_test"] == 0
    assert near["pairs_by_threshold"] == {"0.5": 0, "0.6": 0, "0.7": 0, "0.8": 0, "0.9": 0}
    assert near["max_jaccard_among_flagged"] is None
    assert near["max_jaccard_among_screened_candidates"] == 0.272727
    assert near["candidate_pairs_screened"] == 145688
    assert near["parameters"]["stochastic"] is False
    assert near["action"] == "flag_for_review_never_delete"
    assert summary["scorer_input_boundary"]["allowed_columns"] == [
        "text_id_kaggle",
        "prompt",
        "full_text",
    ]
    private_payload = json.loads((private_dir / "near_duplicates_private.json").read_text())
    assert private_payload["near_duplicate_candidates"] == []
    assert summary["privacy_controls"]["private_details_written"] is True

    serialized = json.dumps(summary)
    _assert_no_forbidden_json_keys(summary)
    _scan_public_payload_for_leaks(serialized, real_dataset)
    report = format_audit_report(summary)
    _scan_public_payload_for_leaks(report, real_dataset)
    assert "782344e99668a3ff508d7410c0eb6e36da70f3b28f81c96e367f1ca04924b06c" in report


@requires_corpus
def test_linkage_and_privacy_audit_matches_documented_findings(
    real_dataset, tmp_path: Path
) -> None:
    private_dir = tmp_path / "results" / "private" / "audit"
    summary = audit_linkage(real_dataset, private_dir=private_dir)

    crosscheck = summary["documentation_crosscheck"]
    assert crosscheck["all_checks_matched"] is True
    assert len(crosscheck["checks"]) == 19
    assert all(check["matches"] for check in crosscheck["checks"])

    overview = summary["raw_file_overview"]
    assert overview["raw_rows"] == 8890
    assert overview["missing_identifier_rows"] == 2408
    assert overview["non_missing_identifier_rows"] == 6482
    assert overview["unique_non_missing_identifiers"] == 6482
    assert overview["duplicate_identifier_values_n"] == 0
    assert overview["duplicate_identifier_rows_n"] == 0
    assert overview["raw_non_missing_ids_not_in_final_n"] == 14
    assert overview["final_ids_absent_from_raw_n"] == 14
    assert overview["final_ids_absent_from_raw_by_split"] == {"development": 14, "test": 0}

    linkage = summary["linkage_by_split"]
    assert linkage["development"]["linked_rows"] == 3897
    assert linkage["development"]["missing_raw_link_rows"] == 14
    assert linkage["test"]["linked_rows"] == 2571
    assert linkage["test"]["missing_raw_link_rows"] == 0
    assert linkage["test"]["linkage_rate"] == 1.0
    assert summary["linkage_combined"] == {
        "final_rows": 6482,
        "linked_rows": 6468,
        "missing_raw_link_rows": 14,
        "duplicate_identifier_match_rows": 0,
    }

    correspondence = summary["text_correspondence"]
    assert correspondence["development"]["exact_n"] == 109
    assert correspondence["development"]["normalized_only_n"] == 2512
    assert correspondence["development"]["normalized_or_exact_n"] == 2621
    assert correspondence["development"]["mismatch_n"] == 1276
    assert correspondence["test"]["exact_n"] == 78
    assert correspondence["test"]["normalized_only_n"] == 1602
    assert correspondence["test"]["normalized_or_exact_n"] == 1680
    assert correspondence["test"]["mismatch_n"] == 891

    test_expected = {
        "Cohesion": 2529,
        "Syntax": 2522,
        "Vocabulary": 2540,
        "Phraseology": 2526,
        "Grammar": 2525,
        "Conventions": 2524,
    }
    for criterion, equal_n in test_expected.items():
        entry = summary["average_vs_final"]["test"][criterion]
        assert entry["comparable_valid_rows"] == 2571
        assert entry["equal_n"] == equal_n
        assert entry["different_n"] == 2571 - equal_n
        assert entry["arithmetic_mean_equals_final_out_of_linked_n"] == 2571
    assert summary["average_vs_final"]["test"]["Cohesion"]["max_abs_difference"] == 1.5
    assert summary["average_vs_final"]["development"]["Cohesion"]["comparable_valid_rows"] == 3896
    assert summary["average_vs_final"]["development"]["Cohesion"]["equal_n"] == 3815
    assert summary["agreement_row_counts"]["test"] == {
        "rows_with_any_analytic_disagreement_n": 218,
        "rows_with_any_analytic_disagreement_rate": 0.084792,
        "rows_with_complete_six_criterion_agreement_n": 2353,
        "rows_with_complete_six_criterion_agreement_rate": 0.915208,
        "rows_with_any_invalid_or_missing_analytic_rating_n": 0,
    }
    assert summary["agreement_row_counts"]["development"][
        "rows_with_any_invalid_or_missing_analytic_rating_n"
    ] == 2
    assert summary["overall_average_vs_final"]["test"]["equal_n"] == 2559
    assert summary["overall_average_vs_final"]["development"]["comparable_valid_rows"] == 3893

    invalid = summary["invalid_or_missing_raw_ratings"]
    assert invalid["all_raw_rows"]["rows"] == 8890
    assert invalid["all_raw_rows"]["rows_with_any_invalid_analytic_rating_n"] == 27
    assert invalid["all_raw_rows"]["rows_with_any_missing_analytic_rating_n"] == 0
    assert invalid["linked_raw_rows"]["rows"] == 6468
    assert invalid["linked_raw_rows"]["rows_with_any_invalid_analytic_rating_n"] == 2
    assert invalid["linked_raw_rows"]["rows_with_any_missing_analytic_rating_n"] == 0
    for column in ("Cohesion_1", "Cohesion_2", "Syntax_1", "Syntax_2", "Overall_1", "Overall_2"):
        if column in invalid["all_raw_rows"]["per_column"]:
            assert invalid["all_raw_rows"]["per_column"][column]["missing_n"] == 0

    flags = summary["privacy_flags"]
    assert flags["raw_file"] == {
        "flag_1_positive_n": 63,
        "flag_2_positive_n": 146,
        "both_flags_positive_n": 21,
        "either_flag_positive_n": 188,
        "either_flag_positive_rate": flags["raw_file"]["either_flag_positive_rate"],
    }
    assert flags["linked_by_split"]["development"]["either_flag_positive_n"] == 85
    assert flags["linked_by_split"]["test"] == {
        "flag_1_positive_n": 16,
        "flag_2_positive_n": 42,
        "both_flags_positive_n": 5,
        "either_flag_positive_n": 53,
        "either_flag_positive_rate": round(53 / 2571, 6),
    }

    eligibility = summary["preliminary_eligibility"]["per_split"]
    assert eligibility["development"]["quarantined_records_n"] == 101
    assert eligibility["development"]["quarantine_reason_counts"] == {
        "privacy_flag_positive": 85,
        "missing_raw_link": 14,
        "duplicate_raw_identifier": 0,
        "invalid_or_missing_raw_rating": 2,
    }
    assert eligibility["development"]["review_required_records_n"] == 3708
    assert eligibility["development"]["preliminary_clean_records_n"] == 102
    assert eligibility["test"]["quarantined_records_n"] == 53
    assert eligibility["test"]["quarantine_reason_counts"] == {
        "privacy_flag_positive": 53,
        "missing_raw_link": 0,
        "duplicate_raw_identifier": 0,
        "invalid_or_missing_raw_rating": 0,
    }
    assert eligibility["test"]["review_required_records_n"] == 2447
    assert eligibility["test"]["preliminary_clean_records_n"] == 71
    assert summary["privacy_or_licensing_resolved"] is False
    assert summary["human_reliability_benchmark_computed"] is False

    # Public output is aggregate-only; private ledger holds per-record detail
    # (IDs/flags only, never full essay text) beneath a private directory.
    serialized = json.dumps(summary)
    _assert_no_forbidden_json_keys(summary)
    _scan_public_payload_for_leaks(serialized, real_dataset)
    report = format_linkage_report(summary)
    _scan_public_payload_for_leaks(report, real_dataset)
    ledger = json.loads((private_dir / "linkage_private_ledger.json").read_text())
    quarantine = json.loads(
        (private_dir / "preliminary_quarantine_ledger.json").read_text()
    )
    assert len(ledger["records"]) == 6482
    assert len(quarantine["records"]) == 154
    for record in ledger["records"]:
        assert set(record).issuperset(
            {
                "split",
                "text_id_kaggle",
                "linkage_status",
                "text_correspondence",
                "privacy_flag_1",
                "privacy_flag_2",
                "privacy_flag_any",
                "preliminary_status",
            }
        )
        assert "full_text" not in record and "Text" not in record
    serialized_ledger = json.dumps(ledger)
    assert '"full_text"' not in serialized_ledger
    assert '"Text"' not in serialized_ledger
    for text in real_dataset.development[TEXT_COLUMN].iloc[:50]:
        assert text not in serialized_ledger


@requires_corpus
def test_eda_findings_on_real_corpus_are_public_safe(real_dataset, tmp_path: Path) -> None:
    summary = compute_eda(real_dataset)
    assert summary["split_sizes"] == {"development": 3911, "test": 2571}
    assert summary["criteria_order"] == list(CRITERIA)
    assert summary["score_grid"] == list(SCORE_GRID)
    comparison_rows = {
        row["column"]: row for row in summary["dev_test_comparison"]["labels"]
    }
    assert len(comparison_rows) == 7
    assert comparison_rows["Overall"]["development_mean"] == 3.1053
    assert comparison_rows["Overall"]["test_mean"] == 3.1029
    assert summary["prompt_frequencies"]["development"]["unique_prompts"] == 44
    assert summary["prompt_frequencies"]["test"]["unique_prompts"] == 44
    dev_prompts = {
        row["prompt"] for row in summary["prompt_frequencies"]["development"]["counts"]
    }
    test_prompts = {
        row["prompt"] for row in summary["prompt_frequencies"]["test"]["counts"]
    }
    assert dev_prompts == test_prompts and len(dev_prompts) == 44
    proficiency_dev = summary["holistic_proficiency_levels"]["development"]
    assert proficiency_dev["preliminary_proficiency_strata"]["low_1.0_2.5"]["count"] == 1062
    assert proficiency_dev["preliminary_proficiency_strata"]["middle_3.0_3.5"]["count"] == 2170
    assert proficiency_dev["preliminary_proficiency_strata"]["high_4.0_5.0"]["count"] == 679
    proficiency_test = summary["holistic_proficiency_levels"]["test"]
    assert proficiency_test["preliminary_proficiency_strata"]["low_1.0_2.5"]["count"] == 677
    assert proficiency_test["preliminary_proficiency_strata"]["middle_3.0_3.5"]["count"] == 1467
    assert proficiency_test["preliminary_proficiency_strata"]["high_4.0_5.0"]["count"] == 427
    spearman = summary["human_criterion_correlations"]["spearman"]["matrix"]
    for index in range(6):
        assert spearman[index][index] == 1.0
    assert 0.6 < spearman[0][1] < 0.7
    assert summary["essay_lengths"]["development"]["characters"]["mean"] == 2334.5224
    assert summary["essay_lengths"]["test"]["characters"]["mean"] == 2296.9312
    assert summary["essay_lengths"]["development"]["characters"]["quantiles"]["q50"] == 2173.0
    assert summary["essay_lengths"]["test"]["characters"]["quantiles"]["q50"] == 2151.0
    missing_test = {
        row["column"]: row["missing_n"]
        for row in summary["missingness_summary"]["test"]
        if row["missing_n"]
    }
    assert missing_test == {"SES": 1}

    serialized = json.dumps(summary)
    _assert_no_forbidden_json_keys(summary)
    _scan_public_payload_for_leaks(serialized, real_dataset)

    out = tmp_path / "eda"
    outputs = generate_eda(real_dataset, out)
    assert len(outputs["tables_written"]) == 8
    assert len(outputs["figures_written"]) == 5
    report = (out / "EDA_Report.md").read_text(encoding="utf-8")
    _scan_public_payload_for_leaks(report, real_dataset)
    for table_name in outputs["tables_written"]:
        table_payload = (out / "tables" / table_name).read_text(encoding="utf-8")
        _scan_public_payload_for_leaks(table_payload, real_dataset)
    for figure_name in outputs["figures_written"]:
        assert (out / "figures" / figure_name).stat().st_size > 1000


@requires_corpus
def test_sampling_utilities_on_development_only_and_no_frozen_held_out_manifest(
    real_dataset,
) -> None:
    protocol = load_protocol()
    assert protocol["held_out_execution_authorized"] is False
    assert protocol["split"]["final_n"] is None
    assert protocol["split"]["final_manifest_sha256"] is None
    assert protocol["split"]["seed"] == 42

    # Public manifest area holds only its README; no frozen selection exists.
    public_manifest_files = sorted(
        path.name for path in PATHS.manifests_dir.glob("*") if path.is_file()
    )
    assert public_manifest_files == ["README.md"]
    assert not list(PATHS.manifests_private.glob("*.json"))

    # Dry-run sampling on development data only, never written to the repo.
    frame = add_proficiency_stratum(real_dataset.development)
    frame = frame.copy()
    frame["eligibility"] = "dry_run_only"
    first = build_sample_manifest(
        frame, 25, split="development", seed=protocol["split"]["seed"], purpose="dev_dry_run"
    )
    second = build_sample_manifest(
        frame.iloc[::-1].reset_index(drop=True),
        25,
        split="development",
        seed=protocol["split"]["seed"],
        purpose="dev_dry_run",
    )
    assert first == second
    assert first["selected_n"] == 25
    assert first["split"] == "development"
    dev_ids = set(real_dataset.development[ID_COLUMN])
    test_ids = set(real_dataset.test[ID_COLUMN])
    selected_ids = {record["essay_id"] for record in first["records"]}
    assert selected_ids.issubset(dev_ids)
    assert selected_ids.isdisjoint(test_ids)
    assert sum(info["allocated"] for info in first["allocation"].values()) == 25
    verify_manifest(first, frame=frame, expected_split="development", expected_seed=42)
    assert "full_text" not in json.dumps(first)


@requires_corpus
def test_committed_public_outputs_are_safe_and_private_outputs_ignored(real_dataset) -> None:
    public_dirs = [PATHS.audit_output_dir, PATHS.eda_output_dir, PATHS.linkage_output_dir]
    public_text_files = []
    for directory in public_dirs:
        assert directory.is_dir()
        for path in directory.rglob("*"):
            assert "private" not in path.parts
            if path.suffix == ".json":
                payload = json.loads(path.read_text(encoding="utf-8"))
                _assert_no_forbidden_json_keys(payload)
                _scan_public_payload_for_leaks(path.read_text(encoding="utf-8"), real_dataset)
                public_text_files.append(path)
            elif path.suffix == ".md":
                _scan_public_payload_for_leaks(path.read_text(encoding="utf-8"), real_dataset)
                public_text_files.append(path)
    assert len(public_text_files) == 14
    assert (PATHS.audit_output_dir / "audit_report.md").is_file()
    assert (PATHS.eda_output_dir / "EDA_Report.md").is_file()
    assert (PATHS.linkage_output_dir / "linkage_report.md").is_file()

    gitignore = (PATHS.root / ".gitignore").read_text(encoding="utf-8")
    for ignored_path in ("/results/private/", "/manifests/private/", "ELLIPSE-Corpus/", "*.csv"):
        assert ignored_path in gitignore
