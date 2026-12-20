"""Unit tests for validated ELLIPSE loading, schema/grid checks and leakage boundary."""

from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd
import pytest

from aes.data.loader import (
    DatasetIntegrityError,
    DatasetSchemaError,
    DatasetValidationError,
    assert_no_forbidden_scorer_columns,
    build_scorer_inputs,
    load_development_only,
    load_ellipse,
    missingness_summary,
    validate_scorer_payload_keys,
)
from aes.data.schema import (
    CRITERIA,
    FORBIDDEN_SCORER_COLUMNS,
    ID_COLUMN,
    LABEL_COLUMNS,
    SCORER_INPUT_COLUMNS,
    text_content_sha256,
)
from conftest import SyntheticCorpus, make_final_row


def test_load_valid_synthetic_corpus(synthetic_corpus: SyntheticCorpus) -> None:
    dataset = synthetic_corpus.load()
    assert len(dataset.development) == 6
    assert len(dataset.test) == 4
    assert len(dataset.raw) == 10
    assert dataset.development[ID_COLUMN].dtype == "str" or dataset.development[ID_COLUMN].map(type).eq(str).all()
    assert all(dataset.development["set"] == "train")
    assert all(dataset.test["set"] == "test")
    assert dataset.manifest["files"]["development"]["sha256"]
    for criterion in LABEL_COLUMNS:
        assert pd.api.types.is_float_dtype(dataset.development[criterion])
        assert pd.api.types.is_float_dtype(dataset.test[criterion])


def test_include_raw_false(synthetic_corpus: SyntheticCorpus) -> None:
    dataset = synthetic_corpus.load(include_raw=False)
    assert dataset.raw is None
    assert len(dataset.development) == 6


def test_preserves_tricky_essay_text_exactly(tmp_path: Path) -> None:
    tricky = (
        '  Leading spaces stay.\r\nSecond line with café, "curly quotes", '
        "an em—dash and <tag>.\n\nTrailing spaces stay   "
    )
    rows = [make_final_row("development", 0, text=tricky)] + [
        make_final_row("development", index) for index in range(1, 4)
    ]
    test_rows = [make_final_row("test", index) for index in range(2)]
    corpus = SyntheticCorpus(tmp_path)
    corpus.build(dev_rows=rows, test_rows=test_rows, raw_rows=[])
    dataset = corpus.load()
    assert dataset.development.loc[dataset.development[ID_COLUMN] == "DEV-001", "full_text"].iloc[0] == tricky
    # Independent csv-module check confirms no parser alteration.
    with (corpus.corpus_dir / "ELLIPSE_Final_github_train.csv").open(
        newline="", encoding="utf-8"
    ) as handle:
        parsed = list(csv.DictReader(handle))
    assert parsed[0]["full_text"] == tricky
    assert text_content_sha256([row["full_text"] for row in parsed]) == dataset.manifest["files"][
        "development"
    ]["text_content_sha256"]


def test_hash_mismatch_and_missing_file_fail(tmp_path: Path, synthetic_corpus: SyntheticCorpus) -> None:
    synthetic_corpus.build(dev_sha_override="0" * 64)
    with pytest.raises(DatasetIntegrityError, match="SHA-256 mismatch"):
        synthetic_corpus.load()

    missing = tmp_path / "does-not-exist.csv"
    with pytest.raises(FileNotFoundError):
        load_ellipse(
            corpus_dir=missing,
            manifest_path=synthetic_corpus.manifest_path,
            include_raw=False,
        )


def test_text_content_hash_mismatch_fails(synthetic_corpus: SyntheticCorpus) -> None:
    synthetic_corpus.build(dev_text_hash_override="f" * 64)
    with pytest.raises(DatasetIntegrityError, match="text content hash"):
        synthetic_corpus.load()


def test_row_count_mismatch_fails(synthetic_corpus: SyntheticCorpus) -> None:
    synthetic_corpus.build(dev_rows_override=99)
    with pytest.raises(DatasetIntegrityError, match="expected 99 rows"):
        synthetic_corpus.load()


def test_manifest_inconsistent_counts_fails(synthetic_corpus: SyntheticCorpus) -> None:
    synthetic_corpus.build(
        official_counts_override={"development": 5, "test": 4, "total": 9}
    )
    with pytest.raises(DatasetIntegrityError, match="official counts"):
        synthetic_corpus.load()


def test_missing_column_fails(synthetic_corpus: SyntheticCorpus) -> None:
    columns = [c for c in synthetic_corpus.dev_rows[0] if c != "Overall"]
    synthetic_corpus.build(dev_columns=columns)
    with pytest.raises(DatasetSchemaError, match="schema mismatch"):
        synthetic_corpus.load()


def test_unexpected_extra_column_fails(synthetic_corpus: SyntheticCorpus) -> None:
    columns = list(synthetic_corpus.dev_rows[0].keys()) + ["unexpected_extra"]
    synthetic_corpus.build(dev_columns=columns)
    with pytest.raises(DatasetSchemaError, match="schema mismatch"):
        synthetic_corpus.load()


def test_reordered_columns_fail(synthetic_corpus: SyntheticCorpus) -> None:
    columns = list(synthetic_corpus.dev_rows[0].keys())
    columns[0], columns[1] = columns[1], columns[0]
    synthetic_corpus.build(dev_columns=columns)
    with pytest.raises(DatasetSchemaError, match="schema mismatch"):
        synthetic_corpus.load()


def test_duplicate_identifiers_fail(synthetic_corpus: SyntheticCorpus) -> None:
    rows = [dict(row) for row in synthetic_corpus.test_rows]
    rows[1]["text_id_kaggle"] = rows[0]["text_id_kaggle"]
    synthetic_corpus.build(test_rows=rows)
    with pytest.raises(DatasetSchemaError, match="duplicate essay identifiers"):
        synthetic_corpus.load()


def test_cross_split_identifier_overlap_fails(synthetic_corpus: SyntheticCorpus) -> None:
    rows = [dict(row) for row in synthetic_corpus.test_rows]
    rows[0]["text_id_kaggle"] = synthetic_corpus.dev_rows[0]["text_id_kaggle"]
    synthetic_corpus.build(test_rows=rows)
    with pytest.raises(DatasetSchemaError, match="split integrity"):
        synthetic_corpus.load()


def test_wrong_split_indicator_fails(synthetic_corpus: SyntheticCorpus) -> None:
    rows = [dict(row) for row in synthetic_corpus.dev_rows]
    rows[0]["set"] = "test"
    synthetic_corpus.build(dev_rows=rows)
    with pytest.raises(DatasetSchemaError, match="split indicator"):
        synthetic_corpus.load()


@pytest.mark.parametrize(
    "column,value",
    [
        ("text_id_kaggle", ""),
        ("full_text", "   "),
        ("prompt", ""),
        ("Cohesion", ""),
        ("Overall", ""),
        ("Syntax", "not-a-number"),
        ("gender", ""),
        ("num_words", ""),
    ],
)
def test_missing_or_malformed_required_values_fail(
    synthetic_corpus: SyntheticCorpus, column: str, value: str
) -> None:
    rows = [dict(row) for row in synthetic_corpus.dev_rows]
    rows[0][column] = value
    synthetic_corpus.build(dev_rows=rows)
    with pytest.raises((DatasetValidationError, DatasetSchemaError)):
        synthetic_corpus.load()


def test_nullable_metadata_missing_is_explicit(synthetic_corpus: SyntheticCorpus) -> None:
    rows = [dict(row) for row in synthetic_corpus.test_rows]
    rows[0]["SES"] = ""
    synthetic_corpus.build(test_rows=rows)
    dataset = synthetic_corpus.load()
    summary = missingness_summary(dataset.test)
    assert summary["SES"]["missing_n"] == 1
    assert summary["SES"]["missing_fraction"] == pytest.approx(0.25)
    assert summary["Cohesion"]["missing_n"] == 0


@pytest.mark.parametrize(
    "column,value",
    [
        ("Cohesion", "1.25"),
        ("Syntax", "0"),
        ("Vocabulary", "5.5"),
        ("Phraseology", "3.3"),
        ("Grammar", "nan"),
        ("Conventions", "inf"),
        ("Overall", "4.25"),
        ("Overall", "abc"),
    ],
)
def test_score_grid_validation(
    synthetic_corpus: SyntheticCorpus, column: str, value: str
) -> None:
    rows = [dict(row) for row in synthetic_corpus.dev_rows]
    rows[0][column] = value
    synthetic_corpus.build(dev_rows=rows)
    with pytest.raises(DatasetValidationError, match="half-point grid"):
        synthetic_corpus.load()


def test_all_half_point_grid_values_are_accepted(tmp_path: Path) -> None:
    from aes.data.schema import SCORE_GRID

    rows = [
        make_final_row(
            "development",
            index,
            Overall=f"{value:.1f}",
            **{criterion: f"{value:.1f}" for criterion in CRITERIA},
        )
        for index, value in enumerate(SCORE_GRID)
    ]
    rows = [dict(row, text_id_kaggle=f"DEV-{i:03d}") for i, row in enumerate(rows)]
    test_rows = [make_final_row("test", 0)]
    corpus = SyntheticCorpus(tmp_path)
    corpus.build(dev_rows=rows, test_rows=test_rows, raw_rows=[])
    dataset = corpus.load()
    assert set(dataset.development["Cohesion"].unique()).issubset(set(SCORE_GRID))
    assert len(dataset.development) == 9


def test_scorer_views_separate_essays_prompts_labels_metadata(
    synthetic_corpus: SyntheticCorpus,
) -> None:
    dataset = synthetic_corpus.load()
    assert list(dataset.essays("development").columns) == [ID_COLUMN, "full_text"]
    assert list(dataset.prompts("development").columns) == [ID_COLUMN, "prompt"]
    assert list(dataset.labels("development").columns) == [ID_COLUMN, *LABEL_COLUMNS]
    metadata_columns = set(dataset.metadata("development").columns)
    assert {"gender", "grade", "race_ethnicity", "SES", "num_words", "task", "set"}.issubset(
        metadata_columns
    )
    assert not metadata_columns.intersection({"full_text", "prompt", *LABEL_COLUMNS})


def test_scorer_inputs_exclude_labels_and_metadata(
    synthetic_corpus: SyntheticCorpus,
) -> None:
    dataset = synthetic_corpus.load()
    scorer = dataset.scorer_inputs("development")
    assert list(scorer.columns) == list(SCORER_INPUT_COLUMNS)
    assert set(scorer.columns).isdisjoint(FORBIDDEN_SCORER_COLUMNS)
    for forbidden in ("Cohesion", "Overall", "gender", "SES", "num_words", "set", "task"):
        assert forbidden not in scorer.columns
    records = dataset.scorer_records("development")
    assert len(records) == len(dataset.development)
    assert all(set(record) == set(SCORER_INPUT_COLUMNS) for record in records)
    # Original frame is untouched by view creation.
    assert "Cohesion" in dataset.development.columns
    scorer.loc[0, "full_text"] = "mutated"
    assert dataset.development.loc[0, "full_text"] != "mutated"


def test_scorer_boundary_guards_reject_forbidden_fields(
    synthetic_corpus: SyntheticCorpus,
) -> None:
    dataset = synthetic_corpus.load()
    with pytest.raises(DatasetValidationError):
        assert_no_forbidden_scorer_columns([ID_COLUMN, "full_text", "prompt", "Cohesion"])
    with pytest.raises(DatasetValidationError):
        validate_scorer_payload_keys(
            {"text_id_kaggle": "x", "prompt": "p", "full_text": "t", "Overall": 3}
        )
    validate_scorer_payload_keys(
        {"text_id_kaggle": "x", "prompt": "p", "full_text": "t"}
    )
    with pytest.raises(DatasetSchemaError):
        build_scorer_inputs(pd.DataFrame({"text_id_kaggle": ["x"], "full_text": ["t"]}))


def test_raw_validation_rejects_bad_flags_and_non_numeric_scores(
    synthetic_corpus: SyntheticCorpus,
) -> None:
    rows = [dict(row) for row in synthetic_corpus.raw_rows]
    rows[0]["Identifying_Info_1"] = "2"
    synthetic_corpus.build(raw_rows=rows)
    with pytest.raises(DatasetValidationError, match="binary 0/1"):
        synthetic_corpus.load()

    rows = [dict(row) for row in synthetic_corpus.raw_rows]
    rows[0]["Cohesion_1"] = "bad"
    synthetic_corpus.build(raw_rows=rows)
    with pytest.raises(DatasetValidationError, match="non-numeric"):
        synthetic_corpus.load()


def test_manifest_schema_validation_fails_on_wrong_criteria(synthetic_corpus: SyntheticCorpus) -> None:
    import json

    manifest = json.loads(synthetic_corpus.manifest_path.read_text())
    manifest["criteria"] = list(reversed(manifest["criteria"]))
    synthetic_corpus.manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(DatasetSchemaError, match="criteria order"):
        synthetic_corpus.load()


def test_development_only_loader_never_needs_test_or_raw_files(
    synthetic_corpus: SyntheticCorpus,
) -> None:
    test_path = synthetic_corpus.corpus_dir / "ELLIPSE_Final_github_test.csv"
    raw_path = synthetic_corpus.corpus_dir / "ellipsis_raw_rater_scores_anon_all_essay.csv"
    test_path.unlink()
    raw_path.unlink()

    dataset = load_development_only(
        corpus_dir=synthetic_corpus.corpus_dir,
        manifest_path=synthetic_corpus.manifest_path,
    )
    assert len(dataset.development) == 6
    assert set(dataset.source_paths) == {"development"}
    assert dataset.source_paths["development"].name == "ELLIPSE_Final_github_train.csv"
    assert not hasattr(dataset, "test") and not hasattr(dataset, "raw")
    assert list(dataset.essays().columns) == [ID_COLUMN, "full_text"]
    assert len(dataset.scorer_records()) == 6
    assert set(dataset.scorer_records()[0]) == set(SCORER_INPUT_COLUMNS)

    # The full loader still requires the deleted held-out/raw files, proving the
    # development-only test exercised a genuinely isolated accessor.
    with pytest.raises(FileNotFoundError):
        synthetic_corpus.load()


def test_development_only_loader_hashes_only_development_file(
    synthetic_corpus: SyntheticCorpus, monkeypatch: pytest.MonkeyPatch
) -> None:
    from aes.data import loader as loader_module

    hashed: list[str] = []
    real_sha256_file = loader_module.sha256_file

    def tracked_sha256_file(path, chunk_size=1024 * 1024):
        hashed.append(Path(path).name)
        return real_sha256_file(path, chunk_size=chunk_size)

    monkeypatch.setattr(loader_module, "sha256_file", tracked_sha256_file)
    dataset = load_development_only(
        corpus_dir=synthetic_corpus.corpus_dir,
        manifest_path=synthetic_corpus.manifest_path,
    )
    assert len(dataset.development) == 6
    assert hashed == ["ELLIPSE_Final_github_train.csv"]
