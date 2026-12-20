"""Unit tests for descriptive EDA outputs and public-safety."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from aes.data.eda import compute_eda, generate_eda
from aes.data.schema import CRITERIA, ID_COLUMN, SCORE_GRID, TEXT_COLUMN
from conftest import SyntheticCorpus


def test_compute_eda_contains_required_tables(synthetic_corpus: SyntheticCorpus) -> None:
    dataset = synthetic_corpus.load(include_raw=False)
    summary = compute_eda(dataset)

    assert summary["split_sizes"] == {"development": 6, "test": 4}
    assert summary["criteria_order"] == list(CRITERIA)
    assert summary["score_grid"] == list(SCORE_GRID)
    assert "development and" in summary["decision_data_policy"].lower() or "development data" in summary["decision_data_policy"].lower()
    for split in ("development", "test"):
        for column in [*CRITERIA, "Overall"]:
            dist = summary["score_distributions"][split][column]
            assert sum(dist["counts"].values()) == summary["split_sizes"][split]
            assert sum(dist["proportions"].values()) == pytest.approx(1.0, abs=1e-4)
        assert summary["prompt_frequencies"][split]["unique_prompts"] == 3
        assert sum(
            row["count"] for row in summary["prompt_frequencies"][split]["counts"]
        ) == summary["split_sizes"][split]
        assert "characters" in summary["essay_lengths"][split]
        assert summary["missingness_summary"][split]
        proficiency = summary["holistic_proficiency_levels"][split]
        assert sum(proficiency["overall_counts"].values()) == summary["split_sizes"][split]
        assert sum(
            entry["count"]
            for entry in proficiency["preliminary_proficiency_strata"].values()
        ) == summary["split_sizes"][split]
    correlations = summary["human_criterion_correlations"]
    assert correlations["spearman"]["criteria_order"] == list(CRITERIA)
    assert len(correlations["spearman"]["matrix"]) == 6
    assert all(len(row) == 6 for row in correlations["spearman"]["matrix"])
    assert len(correlations["pearson"]["matrix"]) == 6
    assert summary["dev_test_comparison"]["labels"]
    assert summary["score_level_frequencies"] == summary["score_distributions"]
    assert summary["criterion_correlations"] == correlations


def test_generate_eda_writes_tables_figures_and_safe_report(
    synthetic_corpus: SyntheticCorpus, tmp_path: Path
) -> None:
    dataset = synthetic_corpus.load(include_raw=False)
    out = tmp_path / "eda"
    outputs = generate_eda(dataset, out)

    assert (out / "eda_summary.json").is_file()
    assert (out / "EDA_Report.md").is_file()
    assert len(outputs["tables_written"]) == 8
    assert len(outputs["figures_written"]) == 5
    for name in outputs["tables_written"]:
        assert (out / "tables" / name).is_file()
    for name in outputs["figures_written"]:
        figure = out / "figures" / name
        assert figure.is_file() and figure.stat().st_size > 0
        assert figure.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    summary = json.loads((out / "eda_summary.json").read_text(encoding="utf-8"))
    report = (out / "EDA_Report.md").read_text(encoding="utf-8")
    summary_json = json.dumps(summary)
    leaked_texts = list(dataset.development[TEXT_COLUMN]) + list(dataset.test[TEXT_COLUMN])
    for text in leaked_texts:
        assert text not in summary_json
        assert text not in report
    for essay_id in list(dataset.development[ID_COLUMN]) + list(dataset.test[ID_COLUMN]):
        assert essay_id not in summary_json
        assert essay_id not in report
    assert "Development data are used for methodological planning" in report
