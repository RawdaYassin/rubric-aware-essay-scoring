"""End-to-end CLI tests for data validation, audit, EDA and linkage scripts."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from conftest import SyntheticCorpus

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"


def _run_script(script: str, args: list[str], tmp_path: Path) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    env["AES_MANIFESTS_DIR"] = str(tmp_path / "manifests")
    return subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / script), *args],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_validate_only_succeeds_and_writes_no_public_outputs(
    synthetic_corpus: SyntheticCorpus, tmp_path: Path
) -> None:
    results_dir = tmp_path / "results"
    result = _run_script(
        "run_audit.py",
        [
            "--corpus-dir",
            str(synthetic_corpus.corpus_dir),
            "--manifest",
            str(synthetic_corpus.manifest_path),
            "--results-dir",
            str(results_dir),
            "--validate-only",
        ],
        tmp_path,
    )
    assert result.returncode == 0, result.stderr
    assert not (results_dir / "audit" / "quality_audit_summary.json").exists()
    assert "Validated development=6 test=4 raw=10" in result.stderr


def test_validate_only_fails_loudly_for_missing_corpus(
    synthetic_corpus: SyntheticCorpus, tmp_path: Path
) -> None:
    result = _run_script(
        "run_audit.py",
        [
            "--corpus-dir",
            str(tmp_path / "does-not-exist"),
            "--manifest",
            str(synthetic_corpus.manifest_path),
            "--results-dir",
            str(tmp_path / "results"),
            "--validate-only",
        ],
        tmp_path,
    )
    assert result.returncode != 0
    assert "FileNotFoundError" in result.stderr or "not found" in result.stderr.lower()


def test_pipeline_scripts_generate_public_and_private_outputs(
    synthetic_corpus: SyntheticCorpus, tmp_path: Path
) -> None:
    results_dir = tmp_path / "results"
    common = [
        "--corpus-dir",
        str(synthetic_corpus.corpus_dir),
        "--manifest",
        str(synthetic_corpus.manifest_path),
        "--results-dir",
        str(results_dir),
    ]
    audit_config = ["--audit-config", str(REPO_ROOT / "config" / "audit.json")]

    audit_result = _run_script("run_audit.py", [*common, *audit_config], tmp_path)
    assert audit_result.returncode == 0, audit_result.stderr
    audit_summary = json.loads(
        (results_dir / "audit" / "quality_audit_summary.json").read_text(encoding="utf-8")
    )
    assert audit_summary["dimensions"]["total_essays"] == 10
    assert "Near-duplicate candidate pairs flagged for review" in audit_result.stderr
    assert (results_dir / "private" / "audit" / "near_duplicates_private.json").is_file()

    eda_result = _run_script("run_eda.py", common, tmp_path)
    assert eda_result.returncode == 0, eda_result.stderr
    assert (results_dir / "eda" / "eda_summary.json").is_file()
    assert (results_dir / "eda" / "EDA_Report.md").is_file()
    assert len(list((results_dir / "eda" / "tables").glob("*.json"))) == 8
    assert len(list((results_dir / "eda" / "figures").glob("*.png"))) == 5
    assert "8 tables, 5 figures" in eda_result.stderr

    linkage_result = _run_script(
        "run_linkage_audit.py", [*common, *audit_config], tmp_path
    )
    assert linkage_result.returncode == 0, linkage_result.stderr
    linkage_summary = json.loads(
        (results_dir / "linkage" / "linkage_summary.json").read_text(encoding="utf-8")
    )
    assert linkage_summary["linkage_combined"]["linked_rows"] == 9
    assert linkage_summary["documentation_crosscheck"]["all_checks_matched"] is False
    assert (results_dir / "private" / "audit" / "linkage_private_ledger.json").is_file()
    assert (
        results_dir / "private" / "audit" / "preliminary_quarantine_ledger.json"
    ).is_file()

    # Public artifacts contain no forbidden keys and valid JSON.
    for path in results_dir.rglob("*.json"):
        if "private" in path.parts:
            continue
        json.loads(path.read_text(encoding="utf-8"))
    for public_text in (
        results_dir / "audit" / "audit_report.md",
        results_dir / "eda" / "EDA_Report.md",
        results_dir / "linkage" / "linkage_report.md",
    ):
        content = public_text.read_text(encoding="utf-8")
        for essay_row in synthetic_corpus.dev_rows + synthetic_corpus.test_rows:
            assert essay_row["full_text"] not in content
            assert essay_row["text_id_kaggle"] not in content
