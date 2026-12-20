"""Synthetic ELLIPSE fixtures for fast, privacy-safe unit tests."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from aes.data.schema import (
    CRITERIA,
    REQUIRED_FINAL_COLUMNS,
    REQUIRED_RAW_COLUMNS,
    SCORE_GRID,
    text_content_sha256,
)

PROMPTS = ("Distance learning", "Benefits of a problem", "Impact of technology")


def make_final_row(
    split: str,
    index: int,
    *,
    essay_id: str | None = None,
    text: str | None = None,
    prompt: str | None = None,
    **overrides: Any,
) -> dict[str, str]:
    """Create one valid synthetic final-split row with varied labels."""
    if split == "development":
        essay_id = essay_id or f"DEV-{index + 1:03d}"
        default_text = (
            f"Synthetic development essay {index + 1} discusses learning and practice. "
            f"Unique detail code D{index + 511}. "
            "It contains multiple sentences and ordinary punctuation."
        )
        overall_grid_index = (index * 2 + 1) % len(SCORE_GRID)
    else:
        essay_id = essay_id or f"TEST-{index + 1:03d}"
        default_text = (
            f"Synthetic held-out essay {index + 1} considers technology and community. "
            f"Unique detail code T{index + 907}. "
            "It contains multiple sentences and ordinary punctuation."
        )
        overall_grid_index = (index * 2) % len(SCORE_GRID)
    scores = {
        criterion: SCORE_GRID[(index * 2 + criterion_index) % len(SCORE_GRID)]
        for criterion_index, criterion in enumerate(CRITERIA)
    }
    row: dict[str, Any] = {
        "text_id_kaggle": essay_id,
        "full_text": default_text if text is None else text,
        "gender": "Female" if index % 2 == 0 else "Male",
        "grade": str(8 + (index % 5)),
        "race_ethnicity": "Hispanic/Latino" if index % 3 else "Asian/Pacific Islander",
        "num_words": str(20 + index),
        "num_words2": str(18 + index),
        "num_words3": str(16 + index),
        "num_sent": str(3 + index % 3),
        "num_para": str(1 + index % 2),
        "num_word_div_para": "15.5",
        "MTLD": "42.0",
        "TTR": "0.72",
        "Type": str(40 + index),
        "Token": str(25 + index),
        "task": "Independent",
        "SES": "Economically disadvantaged" if index % 2 == 0 else "Not economically disadvantaged",
        "prompt": prompt or PROMPTS[index % len(PROMPTS)],
        "Overall": f"{SCORE_GRID[overall_grid_index]:.1f}",
        "set": "train" if split == "development" else "test",
    }
    for criterion, value in scores.items():
        row[criterion] = f"{value:.1f}"
    row.update({key: str(value) for key, value in overrides.items()})
    return row


def make_raw_row(
    essay_id: str,
    text: str,
    *,
    overall: str = "3",
    scores: dict[str, Any] | None = None,
    rater_1: str | None = None,
    rater_2: str | None = None,
    flag_1: int = 0,
    flag_2: int = 0,
    filename: str | None = None,
) -> dict[str, Any]:
    """Create one synthetic raw-rater row."""
    scores = scores or {criterion: "3" for criterion in CRITERIA}
    row: dict[str, Any] = {
        "Filename": filename or f"raw-{essay_id or 'missing'}",
        "text_id_kaggle": essay_id,
        "Text": text,
        "Rater_1": rater_1 or "rater_1",
        "Overall_1": overall,
        "Identifying_Info_1": str(flag_1),
        "Rater_2": rater_2 or "rater_2",
        "Overall_2": overall,
        "Identifying_Info_2": str(flag_2),
    }
    for criterion in CRITERIA:
        row[f"{criterion}_1"] = str(scores.get(criterion, "3"))
        row[f"{criterion}_2"] = str(scores.get(criterion, "3"))
    return {column: row[column] for column in REQUIRED_RAW_COLUMNS}


def _write_csv(path: Path, columns: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in columns})


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class SyntheticCorpus:
    """Builder for a valid synthetic corpus and mutable manifests."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.corpus_dir = root / "ELLIPSE-Corpus"
        self.manifest_path = root / "data_manifest.json"
        self.corpus_dir.mkdir(parents=True, exist_ok=True)
        self.dev_rows = [
            make_final_row("development", index) for index in range(6)
        ]
        self.test_rows = [make_final_row("test", index) for index in range(4)]
        self._build_default_raw()

    def _build_default_raw(self) -> None:
        raw_rows: list[dict[str, Any]] = []
        # Development: first five linked exactly and matching labels; DEV-006 unlinked.
        for row in self.dev_rows[:5]:
            raw_rows.append(
                make_raw_row(
                    row["text_id_kaggle"],
                    row["full_text"],
                    overall=row["Overall"],
                    scores={criterion: row[criterion] for criterion in CRITERIA},
                )
            )
        # Test-001: exact text, matching labels, both flags positive.
        row = self.test_rows[0]
        raw_rows.append(
            make_raw_row(
                row["text_id_kaggle"],
                row["full_text"],
                overall=row["Overall"],
                scores={criterion: row[criterion] for criterion in CRITERIA},
                flag_1=1,
                flag_2=1,
            )
        )
        # Test-002: normalized-only text (case/whitespace), matching labels, flag 2.
        row = self.test_rows[1]
        raw_rows.append(
            make_raw_row(
                row["text_id_kaggle"],
                "  " + row["full_text"].upper().replace(". ", ".\n\n") + "  ",
                overall=row["Overall"],
                scores={criterion: row[criterion] for criterion in CRITERIA},
                flag_2=1,
            )
        )
        # Test-003: mismatch text and Cohesion average disagrees with final label.
        row = self.test_rows[2]
        mismatched_scores = {criterion: row[criterion] for criterion in CRITERIA}
        mismatched_scores["Cohesion"] = "4"
        raw_rows.append(
            make_raw_row(
                row["text_id_kaggle"],
                "A substantially different raw text version with changed wording.",
                overall=row["Overall"],
                scores=mismatched_scores,
            )
        )
        # Test-004: exact text but invalid raw rating 0 for Cohesion rater 1 only;
        # rater 2 remains valid.
        row = self.test_rows[3]
        invalid_scores = {criterion: row[criterion] for criterion in CRITERIA}
        invalid_scores["Cohesion"] = "0"
        invalid_raw_row = make_raw_row(
            row["text_id_kaggle"],
            row["full_text"],
            overall=row["Overall"],
            scores=invalid_scores,
        )
        invalid_raw_row["Cohesion_2"] = row["Cohesion"]
        raw_rows.append(invalid_raw_row)
        # One raw row with missing identifier.
        raw_rows.append(
            make_raw_row("", "Raw essay without an identifier.", filename="raw-missing-id")
        )
        self.raw_rows = raw_rows

    def build(
        self,
        *,
        dev_rows: list[dict[str, Any]] | None = None,
        test_rows: list[dict[str, Any]] | None = None,
        raw_rows: list[dict[str, Any]] | None = None,
        dev_columns: list[str] | None = None,
        test_columns: list[str] | None = None,
        raw_columns: list[str] | None = None,
        dev_sha_override: str | None = None,
        test_sha_override: str | None = None,
        raw_sha_override: str | None = None,
        dev_text_hash_override: str | None = None,
        dev_rows_override: int | None = None,
        raw_rows_override: int | None = None,
        official_counts_override: dict[str, int] | None = None,
        allow_missing_raw_ids: bool = True,
    ) -> "SyntheticCorpus":
        if dev_rows is not None:
            self.dev_rows = dev_rows
        if test_rows is not None:
            self.test_rows = test_rows
        if raw_rows is not None:
            self.raw_rows = raw_rows
        dev_columns = list(dev_columns or REQUIRED_FINAL_COLUMNS)
        test_columns = list(test_columns or REQUIRED_FINAL_COLUMNS)
        raw_columns = list(raw_columns or REQUIRED_RAW_COLUMNS)
        _write_csv(self.corpus_dir / "ELLIPSE_Final_github_train.csv", dev_columns, self.dev_rows)
        _write_csv(self.corpus_dir / "ELLIPSE_Final_github_test.csv", test_columns, self.test_rows)
        _write_csv(
            self.corpus_dir / "ellipsis_raw_rater_scores_anon_all_essay.csv",
            raw_columns,
            self.raw_rows,
        )
        dev_path = self.corpus_dir / "ELLIPSE_Final_github_train.csv"
        test_path = self.corpus_dir / "ELLIPSE_Final_github_test.csv"
        raw_path = self.corpus_dir / "ellipsis_raw_rater_scores_anon_all_essay.csv"
        manifest = {
            "manifest_version": 1,
            "dataset": "ELLIPSE-SYNTHETIC",
            "criteria": list(CRITERIA),
            "score_grid": list(SCORE_GRID),
            "text_hash_definition": "test definition",
            "official_counts": official_counts_override
            or {
                "development": len(self.dev_rows),
                "test": len(self.test_rows),
                "total": len(self.dev_rows) + len(self.test_rows),
            },
            "files": {
                "development": {
                    "filename": dev_path.name,
                    "sha256": dev_sha_override or _sha256_file(dev_path),
                    "rows": dev_rows_override if dev_rows_override is not None else len(self.dev_rows),
                    "split_indicator": "train",
                    "split_column": "set",
                    "id_column": "text_id_kaggle",
                    "text_column": "full_text",
                    "text_content_sha256": dev_text_hash_override
                    or text_content_sha256([row.get("full_text", "") for row in self.dev_rows]),
                    "columns": list(REQUIRED_FINAL_COLUMNS),
                },
                "test": {
                    "filename": test_path.name,
                    "sha256": test_sha_override or _sha256_file(test_path),
                    "rows": len(self.test_rows),
                    "split_indicator": "test",
                    "split_column": "set",
                    "id_column": "text_id_kaggle",
                    "text_column": "full_text",
                    "text_content_sha256": text_content_sha256(
                        [row.get("full_text", "") for row in self.test_rows]
                    ),
                    "columns": list(REQUIRED_FINAL_COLUMNS),
                },
                "raw_raters": {
                    "filename": raw_path.name,
                    "sha256": raw_sha_override or _sha256_file(raw_path),
                    "rows": raw_rows_override if raw_rows_override is not None else len(self.raw_rows),
                    "id_column": "text_id_kaggle",
                    "text_column": "Text",
                    "allow_missing_ids": allow_missing_raw_ids,
                    "text_content_sha256": text_content_sha256(
                        [str(row.get("Text", "")) for row in self.raw_rows]
                    ),
                    "columns": list(REQUIRED_RAW_COLUMNS),
                },
            },
        }
        self.manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return self

    def load(self, *, include_raw: bool = True, validate_hashes: bool = True):
        from aes.data.loader import load_ellipse

        return load_ellipse(
            corpus_dir=self.corpus_dir,
            manifest_path=self.manifest_path,
            include_raw=include_raw,
            validate_hashes=validate_hashes,
        )


@pytest.fixture
def synthetic_corpus(tmp_path: Path) -> SyntheticCorpus:
    corpus = SyntheticCorpus(tmp_path)
    corpus.build()
    return corpus
