"""Privacy and data-eligibility controls for restricted corpus handling.

Automated checks in T01 flag records for review and quarantine questionable
records into Git-ignored private outputs. They do NOT resolve privacy,
licensing, hosted-processing authorization or student-level independence.
No essay text or per-record privacy flag is written to public reports.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from aes.config import ProjectPaths, get_paths
from aes.serialization import to_jsonable

# Keys that must never appear in a public aggregate JSON payload.
PUBLIC_FORBIDDEN_KEYS: frozenset[str] = frozenset(
    {
        "full_text",
        "Text",
        "essay_text",
        "raw_text",
        "Text_raw",
        "Identifying_Info_1",
        "Identifying_Info_2",
        "privacy_flag_1",
        "privacy_flag_2",
        "Rater_1",
        "Rater_2",
        "rater_1",
        "rater_2",
        "text_id_kaggle",
        "essay_id",
        "dev_id",
        "test_id",
        "raw_id",
        "raw_identifier",
    }
)


class PrivacyViolationError(ValueError):
    """Raised when restricted data is routed to a public artifact."""


def assert_public_payload_safe(payload: Any, *, context: str = "public payload") -> None:
    """Recursively reject example-level or restricted keys in a public payload."""
    if isinstance(payload, Mapping):
        for key, value in payload.items():
            if str(key) in PUBLIC_FORBIDDEN_KEYS:
                raise PrivacyViolationError(
                    f"{context}: forbidden restricted key {key!r} in public output"
                )
            assert_public_payload_safe(value, context=context)
    elif isinstance(payload, (list, tuple)):
        for item in payload:
            assert_public_payload_safe(item, context=context)


def _write_json(path: Path, payload: Any, *, public: bool) -> Path:
    if public:
        assert_public_payload_safe(payload, context=str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(to_jsonable(payload), handle, indent=2, sort_keys=True, ensure_ascii=False)
        handle.write("\n")
    return path


def write_public_json(path: str | Path, payload: Any) -> Path:
    """Write a JSON aggregate after verifying no restricted keys are present."""
    return _write_json(Path(path), payload, public=True)


def write_private_json(path: str | Path, payload: Any) -> Path:
    """Write restricted per-record detail to a private (Git-ignored) path.

    Callers should place private files under `results/private/` or
    `manifests/private/`; both directories are excluded by `.gitignore`.
    """
    return _write_json(Path(path), payload, public=False)


def write_public_text(path: str | Path, text: str) -> Path:
    """Write a human-readable public report (aggregates only)."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("w", encoding="utf-8") as handle:
        handle.write(text)
    return file_path


def private_output_path(paths: ProjectPaths, *parts: str) -> Path:
    """Resolve a restricted output strictly beneath results/private/."""
    target = paths.results_private.joinpath(*parts)
    root = paths.results_private.resolve()
    resolved_parent = target.parent.resolve()
    if root != resolved_parent and root not in resolved_parent.parents:
        raise PrivacyViolationError(f"Private output escapes restricted directory: {target}")
    return target


def public_output_path(paths: ProjectPaths, *parts: str) -> Path:
    """Resolve a public output and reject paths under private directories."""
    target = paths.results_dir.joinpath(*parts)
    parts_set = set(target.parts)
    if "private" in parts_set or "raw" in parts_set:
        raise PrivacyViolationError(f"Public output targets restricted directory: {target}")
    return target


def public_outputs_for_paths(paths: ProjectPaths | None = None) -> ProjectPaths:
    return paths if paths is not None else get_paths()
