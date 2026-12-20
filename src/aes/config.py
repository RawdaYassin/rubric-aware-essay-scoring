"""Centralized, project-relative configuration and path management.

No absolute machine-specific paths are stored in configuration. Paths are
resolved relative to the repository root, with optional environment overrides
for tests or relocated checkouts:

- AES_PROJECT_ROOT: repository root containing config/, ELLIPSE-Corpus/, results/
- AES_CORPUS_DIR: local corpus directory (default: <root>/ELLIPSE-Corpus)
- AES_RESULTS_DIR: results directory (default: <root>/results)
- AES_MANIFESTS_DIR: manifests directory (default: <root>/manifests)
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def project_root() -> Path:
    """Return the repository root without hardcoding an absolute path."""
    env_root = os.environ.get("AES_PROJECT_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()
    # src/aes/config.py -> src/aes -> src -> repository root
    return Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class ProjectPaths:
    """Resolved project paths used by scripts and library code."""

    root: Path
    corpus_dir: Path
    config_dir: Path
    results_dir: Path
    results_private: Path
    manifests_dir: Path
    manifests_private: Path
    docs_dir: Path
    data_manifest: Path
    audit_config: Path
    protocol_config: Path

    @property
    def audit_output_dir(self) -> Path:
        return self.results_dir / "audit"

    @property
    def eda_output_dir(self) -> Path:
        return self.results_dir / "eda"

    @property
    def linkage_output_dir(self) -> Path:
        return self.results_dir / "linkage"

    @property
    def rubric_config(self) -> Path:
        return self.config_dir / "rubric.json"

    @property
    def rubric_output_dir(self) -> Path:
        return self.results_dir / "rubric"

    def ensure_output_dirs(self) -> None:
        """Create output directories, including Git-ignored private areas."""
        for path in (
            self.audit_output_dir,
            self.eda_output_dir,
            self.linkage_output_dir,
            self.results_private,
            self.manifests_dir,
            self.manifests_private,
        ):
            path.mkdir(parents=True, exist_ok=True)


def get_paths(
    *,
    root: str | Path | None = None,
    corpus_dir: str | Path | None = None,
    results_dir: str | Path | None = None,
    manifests_dir: str | Path | None = None,
) -> ProjectPaths:
    """Build project paths with explicit arguments, env vars, or defaults."""
    if root is not None:
        root_path = Path(root).expanduser().resolve()
    elif os.environ.get("AES_PROJECT_ROOT"):
        root_path = Path(os.environ["AES_PROJECT_ROOT"]).expanduser().resolve()
    else:
        root_path = project_root()

    if corpus_dir is not None:
        corpus_path = Path(corpus_dir).expanduser().resolve()
    elif os.environ.get("AES_CORPUS_DIR"):
        corpus_path = Path(os.environ["AES_CORPUS_DIR"]).expanduser().resolve()
    else:
        corpus_path = root_path / "ELLIPSE-Corpus"

    if results_dir is not None:
        results_path = Path(results_dir).expanduser().resolve()
    elif os.environ.get("AES_RESULTS_DIR"):
        results_path = Path(os.environ["AES_RESULTS_DIR"]).expanduser().resolve()
    else:
        results_path = root_path / "results"

    if manifests_dir is not None:
        manifests_path = Path(manifests_dir).expanduser().resolve()
    elif os.environ.get("AES_MANIFESTS_DIR"):
        manifests_path = Path(os.environ["AES_MANIFESTS_DIR"]).expanduser().resolve()
    else:
        manifests_path = root_path / "manifests"

    config_dir = root_path / "config"
    return ProjectPaths(
        root=root_path,
        corpus_dir=corpus_path,
        config_dir=config_dir,
        results_dir=results_path,
        results_private=results_path / "private",
        manifests_dir=manifests_path,
        manifests_private=manifests_path / "private",
        docs_dir=root_path / "docs",
        data_manifest=config_dir / "data_manifest.json",
        audit_config=config_dir / "audit.json",
        protocol_config=config_dir / "protocol.initial.json",
    )


def load_json(path: str | Path) -> dict[str, Any]:
    """Load a JSON object from disk with a clear error on failure."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {file_path}")
    with file_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {file_path}")
    return data


def load_data_manifest(path: str | Path | None = None) -> dict[str, Any]:
    """Load the data integrity manifest (hashes, schemas, official counts)."""
    resolved = Path(path) if path is not None else get_paths().data_manifest
    return load_json(resolved)


def load_audit_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load audit parameters (normalization, near-duplicate, eligibility)."""
    resolved = Path(path) if path is not None else get_paths().audit_config
    return load_json(resolved)


def load_protocol(path: str | Path | None = None) -> dict[str, Any]:
    """Load the preserved initial protocol configuration without modifying it."""
    resolved = Path(path) if path is not None else get_paths().protocol_config
    return load_json(resolved)


def load_rubric_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load non-sensitive rubric source provenance/extraction configuration."""
    resolved = Path(path) if path is not None else get_paths().rubric_config
    return load_json(resolved)


def default_seed() -> int:
    """Return the preregistered sampling seed from the preserved protocol."""
    try:
        seed = int(load_protocol()["split"]["seed"])
    except (KeyError, TypeError, ValueError):
        seed = 42
    return seed
