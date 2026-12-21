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


def _synthetic_rubric_config(tmp_path: Path, docx_path: Path) -> Path:
    import hashlib

    config = json.loads(
        (REPO_ROOT / "config" / "rubric.json").read_text(encoding="utf-8")
    )
    config["source"]["documented_sha256"] = hashlib.sha256(
        docx_path.read_bytes()
    ).hexdigest()
    config_path = tmp_path / "rubric_synthetic_config.json"
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    return config_path


def test_rubric_extraction_and_condition_scripts_run_end_to_end(
    tmp_path: Path,
) -> None:
    from aes.canonical_json import canonical_json_sha256
    from aes.rubrics.canonical import validate_canonical_rubric
    from aes.rubrics.conditions import (
        CONDITIONS,
        generate_condition_payloads,
        load_protocol_shuffle_mapping,
    )
    from rubric_docx import build_synthetic_rubric_docx

    corpus_dir = tmp_path / "corpus"
    docx_path = corpus_dir / "ELL_Rubrics.docx"
    benchmark = build_synthetic_rubric_docx(docx_path)
    rubric_config = _synthetic_rubric_config(tmp_path, docx_path)
    results_dir = tmp_path / "results"

    extraction_result = _run_script(
        "run_rubric_extraction.py",
        [
            "--corpus-dir",
            str(corpus_dir),
            "--results-dir",
            str(results_dir),
            "--rubric-config",
            str(rubric_config),
        ],
        tmp_path,
    )
    assert extraction_result.returncode == 0, extraction_result.stderr
    assert "Verified source SHA-256 and 30/30 descriptor cells" in extraction_result.stderr

    private_canonical = results_dir / "private" / "rubric" / "canonical_rubric.json"
    public_provenance = results_dir / "rubric" / "extraction_provenance.json"
    assert private_canonical.is_file() and public_provenance.is_file()
    canonical_bytes = private_canonical.read_bytes()
    assert not canonical_bytes.endswith(b"\n")
    canonical = json.loads(canonical_bytes.decode("utf-8"))
    validate_canonical_rubric(canonical)
    for (criterion, level), descriptor in benchmark.items():
        assert canonical["descriptors"][criterion][level] == descriptor

    provenance_text = public_provenance.read_text(encoding="utf-8")
    provenance = json.loads(provenance_text)
    assert provenance["descriptor_counts"]["verified_against_source"] == 30
    assert provenance["canonical_rubric_json_sha256"] == canonical_json_sha256(
        canonical
    )
    for descriptor in benchmark.values():
        assert descriptor not in provenance_text
    for needle in ("SENTINEL", "MUST_NOT_APPEAR", "GLOSSARY"):
        assert needle not in provenance_text

    conditions_result = _run_script(
        "run_rubric_conditions.py",
        ["--results-dir", str(results_dir)],
        tmp_path,
    )
    assert conditions_result.returncode == 0, conditions_result.stderr
    assert "all checks passed=True" in conditions_result.stderr
    public_report = results_dir / "rubric" / "integrity_report.json"
    report_text = public_report.read_text(encoding="utf-8")
    report = json.loads(report_text)
    assert report["all_checks_passed"] is True
    assert all(report["checks"].values())
    assert report["descriptor_counts"] == {
        "canonical": 30,
        "full": 30,
        "names": 0,
        "shuffled": 30,
    }
    mapping = load_protocol_shuffle_mapping()
    assert report["shuffle_mapping_display_to_source"] == mapping
    assert report["template_and_contract_sha256"]["system_instruction_sha256"] == (
        "eb0f5776671bfdb6ffa83d463519c6034d9181fb843ef783ee590833a62461bc"
    )
    assert report["extraction_provenance"] == provenance

    generated = generate_condition_payloads(canonical, mapping=mapping)
    for condition in CONDITIONS:
        payload_path = (
            results_dir / "private" / "rubric" / "conditions" / f"{condition}.json"
        )
        payload_bytes = payload_path.read_bytes()
        assert not payload_bytes.endswith(b"\n")
        assert payload_bytes == json.dumps(
            generated[condition],
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        assert report["condition_payload_sha256"][condition] == canonical_json_sha256(
            generated[condition]
        )
        payload_text = payload_bytes.decode("utf-8")
        if condition == "names":
            assert "descriptors" not in payload_text
        else:
            assert '"descriptors"' in payload_text

    for public_text in (provenance_text, report_text):
        for descriptor in benchmark.values():
            assert descriptor not in public_text
        for forbidden in (
            "SENTINEL",
            "MUST_NOT_APPEAR",
            "GLOSSARY",
            "full_text",
            "text_id_kaggle",
        ):
            assert forbidden not in public_text


def test_rubric_extraction_script_fails_closed_on_hash_mismatch(
    tmp_path: Path,
) -> None:
    from rubric_docx import build_synthetic_rubric_docx

    corpus_dir = tmp_path / "corpus"
    docx_path = corpus_dir / "ELL_Rubrics.docx"
    build_synthetic_rubric_docx(docx_path)
    config = json.loads(
        (REPO_ROOT / "config" / "rubric.json").read_text(encoding="utf-8")
    )
    config["source"]["documented_sha256"] = "0" * 64
    config_path = tmp_path / "wrong_hash_config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    results_dir = tmp_path / "results"

    result = _run_script(
        "run_rubric_extraction.py",
        [
            "--corpus-dir",
            str(corpus_dir),
            "--results-dir",
            str(results_dir),
            "--rubric-config",
            str(config_path),
        ],
        tmp_path,
    )
    assert result.returncode != 0
    assert "RubricSourceHashError" in result.stderr
    assert "SHA-256 mismatch" in result.stderr
    assert not (results_dir / "private" / "rubric" / "canonical_rubric.json").exists()
    assert not (results_dir / "rubric" / "extraction_provenance.json").exists()


def test_rubric_conditions_script_requires_extracted_canonical_rubric(
    tmp_path: Path,
) -> None:
    results_dir = tmp_path / "results"
    result = _run_script(
        "run_rubric_conditions.py",
        ["--results-dir", str(results_dir)],
        tmp_path,
    )
    assert result.returncode != 0
    assert "Canonical rubric JSON not found" in result.stderr
    assert not (results_dir / "rubric" / "integrity_report.json").exists()
    assert not (results_dir / "private" / "rubric" / "conditions").exists()


def test_propose_eligible_ids_main_scoring_rule_is_separate_from_strict_linkage(
    tmp_path: Path,
) -> None:
    ledger = {
        "records": [
            {
                "split": "test",
                "text_id_kaggle": "TEST-A",
                "preliminary_status": "preliminary_clean",
                "quarantine_reasons": [],
                "review_reasons": [],
            },
            {
                "split": "test",
                "text_id_kaggle": "TEST-B",
                "preliminary_status": "review_required",
                "quarantine_reasons": [],
                "review_reasons": ["raw_text_not_exact"],
            },
            {
                "split": "test",
                "text_id_kaggle": "TEST-C",
                "preliminary_status": "quarantined",
                "quarantine_reasons": ["privacy_flag_positive"],
                "review_reasons": [],
            },
            {
                "split": "test",
                "text_id_kaggle": "TEST-D",
                "preliminary_status": "preliminary_clean",
                "quarantine_reasons": [],
                "review_reasons": [],
            },
            {
                "split": "test",
                "text_id_kaggle": "TEST-E",
                "preliminary_status": "review_required",
                "quarantine_reasons": [],
                "review_reasons": ["raw_average_disagrees_with_final_label"],
            },
            {
                "split": "development",
                "text_id_kaggle": "DEV-X",
                "preliminary_status": "preliminary_clean",
                "quarantine_reasons": [],
                "review_reasons": [],
            },
        ]
    }
    near = {
        "near_duplicate_candidates": [
            {"development_id": "DEV-X", "test_id": "TEST-D", "jaccard": 0.5}
        ]
    }
    ledger_path = tmp_path / "ledger.json"
    near_path = tmp_path / "near.json"
    ledger_path.write_text(json.dumps(ledger), encoding="utf-8")
    near_path.write_text(json.dumps(near), encoding="utf-8")
    private_out = tmp_path / "private" / "test_PROPOSAL.json"
    summary_out = tmp_path / "heldout_eligibility.json"

    main_result = _run_script(
        "propose_eligible_ids.py",
        [
            "--scope",
            "test",
            "--rule",
            "main_scoring",
            "--ledger",
            str(ledger_path),
            "--near-duplicates",
            str(near_path),
            "--output",
            str(private_out),
            "--summary-output",
            str(summary_out),
        ],
        tmp_path,
    )
    assert main_result.returncode == 0, main_result.stderr
    assert json.loads(private_out.read_text()) == ["TEST-A", "TEST-B", "TEST-E"]
    summary = json.loads(summary_out.read_text())
    assert summary["eligible_records_n"] == 3
    assert summary["excluded_records_n"] == 2
    assert summary["exclusion_reason_counts_nonexclusive"] == {
        "privacy_flag_positive": 1,
        "missing_raw_link": 0,
        "duplicate_raw_identifier": 0,
        "invalid_or_missing_raw_rating": 0,
        "near_duplicate_candidate": 1,
    }
    assert summary["strict_human_reliability_pool_n"] == 1
    assert summary["authorization_granted"] is False
    assert "TEST-" not in summary_out.read_text()

    strict_out = tmp_path / "private" / "strict_PROPOSAL.json"
    strict_result = _run_script(
        "propose_eligible_ids.py",
        [
            "--scope",
            "test",
            "--rule",
            "strict_preliminary_clean",
            "--ledger",
            str(ledger_path),
            "--near-duplicates",
            str(near_path),
            "--output",
            str(strict_out),
        ],
        tmp_path,
    )
    assert strict_result.returncode == 0, strict_result.stderr
    assert json.loads(strict_out.read_text()) == ["TEST-A"]
