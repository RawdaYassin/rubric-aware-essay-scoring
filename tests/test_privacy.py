"""Unit tests for privacy guards, private path isolation and config hygiene."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from aes.config import (
    default_seed,
    get_paths,
    load_audit_config,
    load_data_manifest,
    load_protocol,
)
from aes.data.privacy import (
    PUBLIC_FORBIDDEN_KEYS,
    PrivacyViolationError,
    assert_public_payload_safe,
    private_output_path,
    public_output_path,
    write_private_json,
    write_public_json,
    write_public_text,
)
from aes.serialization import to_jsonable
from aes.logging_utils import configure_logging


def test_public_payload_guard_rejects_every_forbidden_key() -> None:
    for key in sorted(PUBLIC_FORBIDDEN_KEYS):
        with pytest.raises(PrivacyViolationError):
            assert_public_payload_safe({key: "value"})
        with pytest.raises(PrivacyViolationError):
            assert_public_payload_safe({"nested": [{"deep": {key: 1}}]})
    # Aggregate count-style keys are intentionally allowed.
    assert_public_payload_safe(
        {
            "flag_1_positive_n": 1,
            "flag_2_positive_n": 2,
            "both_flags_positive_n": 0,
            "rater_1_unique_n": 23,
            "text_correspondence": {"exact_n": 78},
        }
    )


def test_public_and_private_json_writers(tmp_path: Path) -> None:
    public_path = write_public_json(tmp_path / "public.json", {"rows": 5})
    assert json.loads(public_path.read_text(encoding="utf-8")) == {"rows": 5}
    with pytest.raises(PrivacyViolationError):
        write_public_json(tmp_path / "bad.json", {"records": [{"full_text": "secret"}]})
    private_path = write_private_json(
        tmp_path / "private" / "ledger.json", {"records": [{"essay_id": "D1"}]}
    )
    assert json.loads(private_path.read_text(encoding="utf-8"))["records"][0]["essay_id"] == "D1"
    report_path = write_public_text(tmp_path / "report.md", "# Aggregate\n")
    assert report_path.read_text(encoding="utf-8") == "# Aggregate\n"


def test_private_and_public_path_containment(tmp_path: Path) -> None:
    paths = get_paths(root=tmp_path, results_dir=tmp_path / "results")
    private_path = private_output_path(paths, "audit", "ledger.json")
    assert private_path == tmp_path / "results" / "private" / "audit" / "ledger.json"
    with pytest.raises(PrivacyViolationError):
        private_output_path(paths, "..", "public.json")
    with pytest.raises(PrivacyViolationError):
        public_output_path(paths, "private", "leak.json")
    with pytest.raises(PrivacyViolationError):
        public_output_path(paths, "raw", "leak.json")
    assert public_output_path(paths, "audit", "summary.json") == (
        tmp_path / "results" / "audit" / "summary.json"
    )
    assert paths.results_private == (tmp_path / "results" / "private").resolve()


def test_environment_overrides_and_relative_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "repo"
    corpus = tmp_path / "corpus"
    results = tmp_path / "results"
    manifests = tmp_path / "manifests"
    monkeypatch.setenv("AES_PROJECT_ROOT", str(root))
    monkeypatch.setenv("AES_CORPUS_DIR", str(corpus))
    monkeypatch.setenv("AES_RESULTS_DIR", str(results))
    monkeypatch.setenv("AES_MANIFESTS_DIR", str(manifests))
    paths = get_paths()
    assert paths.root == root.resolve()
    assert paths.corpus_dir == corpus.resolve()
    assert paths.results_dir == results.resolve()
    assert paths.manifests_dir == manifests.resolve()
    assert paths.manifests_private == (manifests / "private").resolve()
    assert paths.data_manifest == (root / "config" / "data_manifest.json").resolve()


def test_repository_configs_are_loadable_and_consistent() -> None:
    manifest = load_data_manifest()
    audit = load_audit_config()
    protocol = load_protocol()
    assert manifest["criteria"] == protocol["criteria_order"]
    assert manifest["score_grid"] == protocol["score_grid"]
    assert manifest["official_counts"] == {
        "development": 3911,
        "test": 2571,
        "total": 6482,
    }
    assert protocol["held_out_execution_authorized"] is False
    assert audit["normalization"]["method"] == "lower_whitespace_collapse"
    assert audit["near_duplicates"]["word_ngram_size"] == 5
    assert audit["near_duplicates"]["jaccard_threshold"] == 0.5
    assert audit["near_duplicates"]["candidate_action"] == "flag_for_review_never_delete"
    assert audit["preliminary_eligibility"]["quarantine_reasons"] == [
        "privacy_flag_positive",
        "missing_raw_link",
        "duplicate_raw_identifier",
        "invalid_or_missing_raw_rating",
    ]
    assert default_seed() == protocol["split"]["seed"] == 42


def test_to_jsonable_handles_numpy_pandas_containers() -> None:
    import numpy as np
    import pandas as pd

    payload = {
        "int": np.int64(3),
        "float": np.float64(1.5),
        "nan": np.float64("nan"),
        "bool": np.bool_(True),
        "na": pd.NA,
        "nat": pd.NaT,
        "nested": [np.int64(1), {"x": np.float64(2.0)}],
    }
    result = to_jsonable(payload)
    assert result == {
        "int": 3,
        "float": 1.5,
        "nan": None,
        "bool": True,
        "na": None,
        "nat": None,
        "nested": [1, {"x": 2.0}],
    }
    json.dumps(result)


def test_configure_logging_returns_logger() -> None:
    logger = configure_logging()
    assert logger.name == "aes"


def test_output_paths_reject_traversal_absolute_and_symlink_escapes(tmp_path: Path) -> None:
    paths = get_paths(root=tmp_path, results_dir=tmp_path / "results")
    paths.results_dir.mkdir(parents=True, exist_ok=True)
    paths.results_private.mkdir(parents=True, exist_ok=True)
    outside = tmp_path / "outside"
    outside.mkdir()

    # Traversal and absolute components are rejected for both namespaces.
    for resolver in (public_output_path, private_output_path):
        with pytest.raises(PrivacyViolationError):
            resolver(paths, "audit", "..", "..", "escape.json")
        with pytest.raises(PrivacyViolationError):
            resolver(paths, "/tmp/absolute-escape.json")
        with pytest.raises(PrivacyViolationError):
            resolver(paths, "..")
        with pytest.raises(PrivacyViolationError):
            resolver(paths, "")
    with pytest.raises(PrivacyViolationError):
        public_output_path(paths, "audit", "..", "private", "leak.json")

    # Public symlink escapes: both directory-symlink traversal and leaf symlinks.
    (paths.results_dir / "public_escape").symlink_to(outside, target_is_directory=True)
    with pytest.raises(PrivacyViolationError):
        public_output_path(paths, "public_escape", "leak.json")
    audit_dir = paths.results_dir / "audit"
    audit_dir.mkdir()
    (audit_dir / "leaf.json").symlink_to(outside / "target.json")
    with pytest.raises(PrivacyViolationError):
        public_output_path(paths, "audit", "leaf.json")

    # Public symlink into private/ is rejected even without a forbidden part.
    (paths.results_dir / "private_alias").symlink_to(
        paths.results_private, target_is_directory=True
    )
    with pytest.raises(PrivacyViolationError):
        public_output_path(paths, "private_alias", "leak.json")

    # Private symlink escapes: directory symlink, leaf symlink and root symlink.
    (paths.results_private / "private_escape").symlink_to(
        outside, target_is_directory=True
    )
    with pytest.raises(PrivacyViolationError):
        private_output_path(paths, "private_escape", "leak.json")
    private_audit = paths.results_private / "audit"
    private_audit.mkdir()
    (private_audit / "leaf.json").symlink_to(outside / "target.json")
    with pytest.raises(PrivacyViolationError):
        private_output_path(paths, "audit", "leaf.json")

    linked_paths = get_paths(root=tmp_path, results_dir=tmp_path / "linked_results")
    linked_paths.results_dir.mkdir(parents=True)
    linked_paths.results_private.symlink_to(outside, target_is_directory=True)
    with pytest.raises(PrivacyViolationError):
        private_output_path(linked_paths, "audit", "leak.json")


def test_public_output_paths_reject_raw_and_indirect_restricted_symlinks(
    tmp_path: Path,
) -> None:
    paths = get_paths(root=tmp_path, results_dir=tmp_path / "results")
    results_dir = paths.results_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    paths.results_private.mkdir(parents=True, exist_ok=True)
    raw_dir = results_dir / "raw"
    raw_dir.mkdir()

    # Direct symbolic link pointing into results/raw/.
    direct_raw_alias = results_dir / "raw_alias"
    direct_raw_alias.symlink_to(raw_dir, target_is_directory=True)
    with pytest.raises(PrivacyViolationError, match="restricted|raw"):
        public_output_path(paths, "raw_alias", "leak.json")

    # Indirect symbolic-link chain: alias -> mid -> results/raw/.
    raw_mid = results_dir / "raw_mid"
    raw_mid.symlink_to(raw_dir, target_is_directory=True)
    indirect_raw_alias = results_dir / "raw_indirect"
    indirect_raw_alias.symlink_to(raw_mid, target_is_directory=True)
    with pytest.raises(PrivacyViolationError, match="restricted|raw"):
        public_output_path(paths, "raw_indirect", "leak.json")

    # Same containment applies to indirect links into results/private/ and to
    # a symlink that points directly at a nested restricted subdirectory.
    private_mid = results_dir / "private_mid"
    private_mid.symlink_to(paths.results_private, target_is_directory=True)
    indirect_private_alias = results_dir / "private_indirect"
    indirect_private_alias.symlink_to(private_mid, target_is_directory=True)
    with pytest.raises(PrivacyViolationError, match="restricted|private"):
        public_output_path(paths, "private_indirect", "leak.json")

    nested_raw_alias = results_dir / "audit_dir" / "raw_nested"
    nested_raw_alias.parent.mkdir(parents=True, exist_ok=True)
    nested_raw_alias.symlink_to(raw_dir, target_is_directory=True)
    with pytest.raises(PrivacyViolationError, match="restricted|raw"):
        public_output_path(paths, "audit_dir", "raw_nested", "leak.json")

    # Ordinary public paths continue to resolve.
    assert public_output_path(paths, "audit", "summary.json") == (
        results_dir / "audit" / "summary.json"
    ).resolve(strict=False)
