"""Unit tests for quality, duplicate, overlap and leakage auditing."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pandas as pd
import pytest

from aes.config import load_audit_config
from aes.data.privacy import PrivacyViolationError, write_public_json
from aes.data.quality import (
    audit_quality,
    duplicate_and_overlap_audit,
    find_near_duplicate_pairs,
    format_audit_report,
    missingness_records,
)
from aes.data.schema import (
    CRITERIA,
    ID_COLUMN,
    SCORE_GRID,
    TEXT_COLUMN,
    normalize_text_basic,
)
from conftest import SyntheticCorpus, make_final_row


def test_normalize_text_basic_documented_behavior() -> None:
    assert normalize_text_basic("  Hello\tWORLD\n\nAgain  ") == "hello world again"
    assert normalize_text_basic("Café.  Next!") == "café. next!"
    # Does not correct spelling or punctuation.
    assert normalize_text_basic("teh cat.") == "teh cat."


def test_duplicate_and_overlap_detection(synthetic_corpus: SyntheticCorpus) -> None:
    dev_rows = [dict(row) for row in synthetic_corpus.dev_rows]
    test_rows = [dict(row) for row in synthetic_corpus.test_rows]
    dev_rows[1]["full_text"] = dev_rows[0]["full_text"]
    dev_rows[2]["full_text"] = "  " + dev_rows[3]["full_text"].upper().replace(" ", "\n") + "  "
    test_rows[0]["full_text"] = "  " + dev_rows[4]["full_text"].upper() + "\n\n"
    synthetic_corpus.build(dev_rows=dev_rows, test_rows=test_rows)
    dataset = synthetic_corpus.load(include_raw=False)
    audit = duplicate_and_overlap_audit(dataset.development, dataset.test)

    assert audit["identifiers"]["development"]["duplicate_groups"] == 0
    assert audit["identifiers"]["test"]["duplicate_groups"] == 0
    assert audit["identifiers"]["cross_partition"]["shared_values"] == 0

    assert audit["exact_essay_text"]["development"]["duplicate_groups"] == 1
    assert audit["exact_essay_text"]["development"]["duplicate_pairs"] == 1
    assert audit["exact_essay_text"]["test"]["duplicate_groups"] == 0
    assert audit["exact_essay_text"]["cross_partition"]["shared_values"] == 0

    assert audit["normalized_essay_text"]["development"]["duplicate_groups"] == 2
    assert audit["normalized_essay_text"]["test"]["duplicate_groups"] == 0
    assert audit["normalized_essay_text"]["cross_partition"]["shared_values"] == 1
    assert audit["normalized_essay_text"]["cross_partition"]["cross_partition_pairs"] == 1


def test_quality_audit_summary_and_public_report(
    synthetic_corpus: SyntheticCorpus, tmp_path: Path
) -> None:
    dataset = synthetic_corpus.load()
    private_dir = tmp_path / "results" / "private" / "audit"
    summary = audit_quality(dataset, private_dir=private_dir)

    assert summary["dimensions"]["development"]["rows"] == 6
    assert summary["dimensions"]["test"]["rows"] == 4
    assert summary["dimensions"]["total_essays"] == 10
    assert summary["source_integrity"]["files"]["development"]["rows"] == 6
    for split, frame in (("development", dataset.development), ("test", dataset.test)):
        for column in [*CRITERIA, "Overall"]:
            dist = summary["score_distributions"][split][column]
            assert sum(dist["counts"].values()) == len(frame)
            assert list(dist["counts"].keys()) == [f"{value:.1f}" for value in SCORE_GRID]
            assert summary["score_ranges"][split][column]["valid_grid"] is True
        assert summary["prompt_distributions"][split]["unique_prompts"] == 3
        lengths = summary["essay_lengths"][split]["characters"]
        assert lengths["min"] <= lengths["quantiles"]["q50"] <= lengths["max"]
        missing = {row["column"]: row for row in summary["missing_values"][split]}
        assert "SES" in missing
    assert summary["near_duplicates"]["candidate_pairs_flagged"] == 0
    assert summary["near_duplicates"]["parameters"]["stochastic"] is False
    assert summary["near_duplicates"]["action"] == "flag_for_review_never_delete"
    assert (private_dir / "near_duplicates_private.json").is_file()

    report = format_audit_report(summary)
    public_json = json.dumps(summary)
    leaked_texts = list(dataset.development[TEXT_COLUMN]) + list(dataset.test[TEXT_COLUMN])
    for text in leaked_texts:
        assert text not in public_json
        assert text not in report
    for essay_id in list(dataset.development[ID_COLUMN]) + list(dataset.test[ID_COLUMN]):
        assert essay_id not in report
    assert "privacy" in report.lower()
    assert "No near-duplicate candidate was deleted" in report


def test_missingness_records_explicit(synthetic_corpus: SyntheticCorpus) -> None:
    rows = [dict(row) for row in synthetic_corpus.test_rows]
    rows[0]["SES"] = ""
    synthetic_corpus.build(test_rows=rows)
    dataset = synthetic_corpus.load(include_raw=False)
    records = {row["column"]: row for row in missingness_records(dataset.test)}
    assert records["SES"]["missing_n"] == 1
    assert records["SES"]["missing_fraction"] == pytest.approx(0.25)
    assert records["Cohesion"]["missing_n"] == 0


def test_public_payload_guard_rejects_restricted_keys(tmp_path: Path) -> None:
    with pytest.raises(PrivacyViolationError):
        write_public_json(tmp_path / "public.json", {"full_text": "synthetic"})
    with pytest.raises(PrivacyViolationError):
        write_public_json(tmp_path / "public.json", {"nested": {"privacy_flag_1": 1}})
    with pytest.raises(PrivacyViolationError):
        write_public_json(tmp_path / "public.json", {"records": [{"text_id_kaggle": "x"}]})
    # Aggregate keys that merely count flags are allowed.
    path = write_public_json(tmp_path / "ok.json", {"flag_1_positive_n": 1})
    assert path.is_file()


def test_near_duplicate_prefix_filter_matches_brute_force() -> None:
    base = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron"
    dev = pd.DataFrame(
        {
            ID_COLUMN: ["D1", "D2", "D3", "D4"],
            TEXT_COLUMN: [
                base,
                "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi",
                "completely different synthetic essay about music, painting and theatre",
                "alpha beta gamma delta epsilon UNRELATED tokens here and elsewhere entirely",
            ],
        }
    )
    test = pd.DataFrame(
        {
            ID_COLUMN: ["T1", "T2", "T3"],
            TEXT_COLUMN: [
                base + " pi rho sigma",
                "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi tau",
                "another unrelated synthetic essay about rivers, mountains and weather",
            ],
        }
    )
    for threshold in (0.4, 0.5, 0.7, 0.85):
        config = load_audit_config()
        config["near_duplicates"]["jaccard_threshold"] = threshold
        pairs = find_near_duplicate_pairs(dev, test, config)
        fast = {
            (pair["development_id"], pair["test_id"]): pair["jaccard"] for pair in pairs
        }
        cache: dict[str, int] = {}

        def shingles(text: str) -> set[int]:
            from aes.data.quality import _shingle_hashes

            section = config["near_duplicates"]
            return _shingle_hashes(
                text,
                k=section["word_ngram_size"],
                token_pattern=section["token_pattern"],
                person=section["hash_person"],
                cache=cache,
            )

        brute: dict[tuple[str, str], float] = {}
        for _, dev_row in dev.iterrows():
            left = shingles(dev_row[TEXT_COLUMN])
            for _, test_row in test.iterrows():
                right = shingles(test_row[TEXT_COLUMN])
                union = len(left | right)
                similarity = len(left & right) / union if union else 0.0
                if similarity >= threshold:
                    brute[(dev_row[ID_COLUMN], test_row[ID_COLUMN])] = round(
                        similarity, 6
                    )
        assert fast == brute, f"prefix filter mismatch at threshold {threshold}"
    assert any(
        pair["development_id"] == "D1" and pair["test_id"] == "T1"
        for pair in find_near_duplicate_pairs(dev, test, load_audit_config())
    )


def test_near_duplicate_detection_is_reproducible_and_order_invariant() -> None:
    dev = pd.DataFrame(
        {
            ID_COLUMN: ["D1", "D2"],
            TEXT_COLUMN: [
                "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu",
                "completely unrelated synthetic essay about history and art museums",
            ],
        }
    )
    test = pd.DataFrame(
        {
            ID_COLUMN: ["T1", "T2"],
            TEXT_COLUMN: [
                "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu extra",
                "another unrelated synthetic essay about biology and plants",
            ],
        }
    )
    config = load_audit_config()
    config["near_duplicates"]["jaccard_threshold"] = 0.5
    pairs_first = find_near_duplicate_pairs(dev, test, config)
    pairs_second = find_near_duplicate_pairs(dev.iloc[::-1].reset_index(drop=True), test.iloc[::-1].reset_index(drop=True), config)
    assert pairs_first == pairs_second
    assert len(pairs_first) == 1
    pair = pairs_first[0]
    assert pair["development_id"] == "D1"
    assert pair["test_id"] == "T1"
    assert pair["jaccard"] >= 0.5
    assert pair["shared_shingles"] == 8

    strict = copy.deepcopy(config)
    strict["near_duplicates"]["jaccard_threshold"] = 0.95
    assert find_near_duplicate_pairs(dev, test, strict) == []


def test_near_duplicate_candidates_flagged_for_review_not_deleted(tmp_path: Path) -> None:
    corpus = SyntheticCorpus(tmp_path)
    dev_rows = [
        make_final_row(
            "development",
            0,
            essay_id="DEV-A",
            text="alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu",
        ),
        make_final_row("development", 1, essay_id="DEV-B"),
    ]
    test_rows = [
        make_final_row(
            "test",
            0,
            essay_id="TEST-A",
            text="alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu extra",
        ),
        make_final_row("test", 1, essay_id="TEST-B"),
    ]
    corpus.build(dev_rows=dev_rows, test_rows=test_rows)
    dataset = corpus.load(include_raw=False)
    before_rows = (len(dataset.development), len(dataset.test))
    private_dir = tmp_path / "private"
    config = load_audit_config()
    config["near_duplicates"]["jaccard_threshold"] = 0.5
    summary = audit_quality(dataset, audit_config=config, private_dir=private_dir)

    assert summary["near_duplicates"]["candidate_pairs_flagged"] == 1
    assert summary["near_duplicates"]["essays_involved_development"] == 1
    assert summary["near_duplicates"]["essays_involved_test"] == 1
    assert summary["near_duplicates"]["max_jaccard_among_flagged"] >= 0.5
    # No essay is deleted or altered by auditing.
    assert (len(dataset.development), len(dataset.test)) == before_rows
    assert len(corpus.dev_rows) == 2 and len(corpus.test_rows) == 2
    private_payload = json.loads(
        (private_dir / "near_duplicates_private.json").read_text(encoding="utf-8")
    )
    assert private_payload["near_duplicate_candidates"][0]["development_id"] == "DEV-A"
    assert private_payload["near_duplicate_candidates"][0]["test_id"] == "TEST-A"
    assert "full_text" not in json.dumps(private_payload)
    report = format_audit_report(summary)
    assert "DEV-A" not in report and "TEST-A" not in report
    assert "alpha beta gamma" not in report


def test_audit_without_private_dir_sets_flag(
    synthetic_corpus: SyntheticCorpus,
) -> None:
    dataset = synthetic_corpus.load(include_raw=False)
    summary = audit_quality(dataset, private_dir=None)
    assert summary["privacy_controls"]["private_details_written"] is False
