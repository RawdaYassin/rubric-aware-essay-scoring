"""Synthetic tests for the additive T07 extended-analysis helpers and privacy guards."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from aes.data.privacy import PrivacyViolationError
from aes.data.schema import CRITERIA, SCORE_GRID

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "t07_extended_analysis.py"
_spec = importlib.util.spec_from_file_location("t07_extended_analysis", SCRIPT)
assert _spec is not None and _spec.loader is not None
t07 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(t07)


def test_spearman_perfect_monotonic_ties_and_constant() -> None:
    assert t07._spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert t07._spearman([1, 2, 3, 4], [40, 30, 20, 10]) == pytest.approx(-1.0)
    assert t07._spearman([1, 1, 2, 2], [1, 2, 3, 4]) == pytest.approx(0.8944271909999159)
    assert t07._spearman([1, 1, 1], [1, 2, 3]) is None
    with pytest.raises(ValueError):
        t07._spearman([], [])
    with pytest.raises(ValueError):
        t07._spearman([1, 2], [1])


def test_ci_handles_finite_missing_and_unstable_replicates() -> None:
    ci = t07._ci(np.arange(100.0))
    assert ci["lower"] == pytest.approx(2.475)
    assert ci["upper"] == pytest.approx(96.525)
    assert ci["undefined"] == 0
    assert ci["replicates"] == 100
    assert ci["unstable"] is False

    mostly = np.arange(100.0)
    mostly[:2] = np.nan
    ci = t07._ci(mostly)
    assert ci["undefined"] == 2
    assert ci["unstable"] is True

    ci = t07._ci(np.array([np.nan, np.nan]))
    assert ci["lower"] is None
    assert ci["upper"] is None
    assert ci["undefined"] == 2
    assert ci["unstable"] is True


def test_fmt_and_markdown_cell_escaping() -> None:
    assert t07._fmt(None) == "NA"
    assert t07._fmt(True) == "yes"
    assert t07._fmt(False) == "no"
    assert t07._fmt(3) == "3"
    assert t07._fmt(0.0) == "0.0000"
    assert t07._fmt(1.23456) == "1.2346"
    assert t07._fmt("text") == "text"
    assert t07._md_cell("a|b\nc") == "a\\|b c"
    assert t07._md_cell(0.0) == "0.0000"


def test_md_table_renders_escaped_rows() -> None:
    table = t07._md_table(["A", "B"], [["x|y", "line\nbreak"], [1, None]])
    assert table == (
        "| A | B |\n"
        "| --- | --- |\n"
        "| x\\|y | line break |\n"
        "| 1 | NA |\n"
    )


def test_distribution_summary_uses_population_sd_and_percentiles() -> None:
    summary = t07._distribution_summary([1, 2, 3, 4])
    assert summary["n"] == 4
    assert summary["mean"] == pytest.approx(2.5)
    assert summary["sd"] == pytest.approx(np.sqrt(1.25))
    assert summary["min"] == 1
    assert summary["q25"] == pytest.approx(1.75)
    assert summary["median"] == pytest.approx(2.5)
    assert summary["q75"] == pytest.approx(3.25)
    assert summary["q90"] == pytest.approx(3.7)
    assert summary["max"] == 4


def test_valid_accepts_only_nonempty_grid_score_matrices() -> None:
    valid = np.array([[1.0, 2.0, 3.0, 4.0, 5.0, 1.5]])
    assert t07._valid(valid) is valid
    with pytest.raises(ValueError):
        t07._valid(np.array([1.0, 2.0, 3.0, 4.0, 5.0, 1.5]))
    with pytest.raises(ValueError):
        t07._valid(np.array([[1.0, 2.0, 3.0, 4.0, 5.0, 1.25]]))
    with pytest.raises(ValueError):
        t07._valid(np.empty((0, 6)))


def test_bootstrap_paired_is_deterministic_and_uses_registered_directions() -> None:
    y = np.array(
        [
            [1.0, 2.0, 3.0, 4.0, 5.0, 1.5],
            [2.0, 3.0, 4.0, 5.0, 1.0, 2.5],
            [3.0, 4.0, 5.0, 1.0, 2.0, 3.5],
            [4.0, 5.0, 1.0, 2.0, 3.0, 4.5],
            [5.0, 1.0, 2.0, 3.0, 4.0, 1.0],
            [1.5, 2.5, 3.5, 4.5, 1.0, 2.0],
            [2.0, 3.0, 4.0, 5.0, 1.0, 3.0],
            [3.0, 4.0, 5.0, 1.0, 2.0, 4.0],
        ],
        dtype=float,
    )
    a = y.copy()
    a[:, 0] = np.where(a[:, 0] < 5.0, a[:, 0] + 0.5, a[:, 0] - 0.5)
    b = y.copy()
    b[:, 1] = np.where(b[:, 1] < 5.0, b[:, 1] + 0.5, b[:, 1] - 0.5)

    first = t07._bootstrap_paired(y, a, b, B=64, seed=2027)
    second = t07._bootstrap_paired(y, a, b, B=64, seed=2027)
    assert first == second
    assert set(first["criteria"]) == set(CRITERIA)
    assert first["delta_qwk_ci"]["replicates"] == 64
    assert first["delta_mae_ci"]["replicates"] == 64
    assert first["delta_macro_qwk"] == pytest.approx(
        float((t07.qwk(y, a) - t07.qwk(y, b)).mean())
    )
    assert first["delta_macro_mae_baseline_minus_condition"] == pytest.approx(
        float(t07.mae(y, b).mean() - t07.mae(y, a).mean())
    )


@pytest.mark.parametrize("key", sorted(t07.EXTRA_FORBIDDEN_KEYS))
def test_public_payload_guard_rejects_t07_forbidden_keys(key: str) -> None:
    with pytest.raises(PrivacyViolationError):
        t07._assert_public_payload_safe({"nested": [{"aggregate": {key: 1}}]}, context="test")


def test_public_payload_guard_allows_aggregate_metrics() -> None:
    t07._assert_public_payload_safe(
        {
            "macro_qwk": 0.18,
            "n": 300,
            "flag_1_positive_n": 4,
            "criteria": {"Cohesion": {"mae": 0.9}},
        },
        context="test",
    )


def test_private_identifier_guard_detects_material_and_allows_safe_text() -> None:
    t07._assert_no_private_identifiers("aggregate only", ("secret-key",), context="test")
    with pytest.raises(PrivacyViolationError, match="private identifier"):
        t07._assert_no_private_identifiers("row secret-key leaked", ("secret-key",), context="test")
    t07._assert_no_private_identifiers("aggregate only", (), context="test")


def _gold_rows() -> dict:
    return {
        "packet_sha256": "a" * 64,
        "rows": [
            {"record_key": "key-1", "scores": [3.0] * 6},
            {"record_key": "key-2", "scores": [1.5] * 6},
        ],
    }


def _human_rows() -> dict:
    return {
        "packet_sha256": "a" * 64,
        "verified_linkage": True,
        "rows": [
            {"record_key": "key-1", "rater1": [2.5] * 6, "rater2": [3.5] * 6},
            {"record_key": "key-2", "rater1": [1.0] * 6, "rater2": [2.0] * 6},
        ],
    }


def test_human_reference_validation_accepts_verified_rows() -> None:
    assert t07._validate_human_reference(_human_rows(), _gold_rows()) == 2
    assert t07._validate_human_reference(None, _gold_rows()) == 0


def test_human_reference_validation_rejects_binding_and_shape_errors() -> None:
    human = _human_rows()
    human["verified_linkage"] = False
    with pytest.raises(ValueError, match="binding"):
        t07._validate_human_reference(human, _gold_rows())

    human = _human_rows()
    human["packet_sha256"] = "b" * 64
    with pytest.raises(ValueError, match="binding"):
        t07._validate_human_reference(human, _gold_rows())

    human = _human_rows()
    human["rows"] = "not-a-list"
    with pytest.raises(ValueError, match="rows missing"):
        t07._validate_human_reference(human, _gold_rows())

    human = _human_rows()
    human["rows"][0]["rater1"] = [2.5] * 5
    with pytest.raises(ValueError, match="shape"):
        t07._validate_human_reference(human, _gold_rows())

    human = _human_rows()
    human["rows"][0]["rater1"] = [2.7] * 6
    human["rows"][0]["rater2"] = [3.3] * 6
    with pytest.raises(ValueError, match="grid"):
        t07._validate_human_reference(human, _gold_rows())


def test_human_reference_validation_rejects_duplicates_unknown_keys_and_mismatch() -> None:
    human = _human_rows()
    human["rows"].append(dict(human["rows"][0]))
    with pytest.raises(ValueError, match="duplicate"):
        t07._validate_human_reference(human, _gold_rows())

    human = _human_rows()
    human["rows"][0]["record_key"] = "unknown"
    with pytest.raises(ValueError, match="duplicate"):
        t07._validate_human_reference(human, _gold_rows())

    human = _human_rows()
    human["rows"][0]["rater1"] = [3.5] * 6
    human["rows"][0]["rater2"] = [3.5] * 6
    with pytest.raises(ValueError, match="average"):
        t07._validate_human_reference(human, _gold_rows())


def test_score_grid_constant_is_frozen() -> None:
    assert SCORE_GRID == (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0)
