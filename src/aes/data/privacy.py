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


_FORBIDDEN_PUBLIC_SEGMENTS: frozenset[str] = frozenset({"private", "raw"})


def _resolve_contained_output_path(
    logical_root: Path,
    *parts: str,
    context: str,
    forbidden_segments: frozenset[str] = frozenset(),
) -> Path:
    """Resolve a relative output path strictly beneath a logical root.

    Rejects empty/absolute components, ``..`` traversal, forbidden path
    segments, and symlink escapes. The logical root itself is never resolved
    (only its canonical parent is used) so a symlink placed at the protected
    output root is also rejected rather than silently followed.
    """
    if not parts:
        raise PrivacyViolationError(f"{context}: at least one relative path component is required")
    for part in parts:
        if not isinstance(part, str) or part == "":
            raise PrivacyViolationError(f"{context}: invalid empty path component")
        relative = Path(part)
        if relative.is_absolute():
            raise PrivacyViolationError(
                f"{context}: absolute path component is not allowed: {part!r}"
            )
        if ".." in relative.parts:
            raise PrivacyViolationError(
                f"{context}: path traversal component is not allowed: {part!r}"
            )
        if any(segment.casefold() in forbidden_segments for segment in relative.parts):
            raise PrivacyViolationError(
                f"{context}: restricted path component is not allowed: {part!r}"
            )

    root = logical_root.expanduser()
    if not root.is_absolute():
        root = root.absolute()
    canonical_root = root.parent.resolve(strict=False) / root.name
    target = canonical_root.joinpath(*parts)
    resolved_target = target.resolve(strict=False)
    if resolved_target == canonical_root or canonical_root not in resolved_target.parents:
        raise PrivacyViolationError(
            f"{context}: path escapes or equals protected root: {target}"
        )
    if forbidden_segments:
        resolved_relative = resolved_target.relative_to(canonical_root)
        if any(
            segment.casefold() in forbidden_segments
            for segment in resolved_relative.parts
        ):
            raise PrivacyViolationError(
                f"{context}: resolved path enters restricted directory: {resolved_target}"
            )
    return resolved_target


def private_output_path(paths: ProjectPaths, *parts: str) -> Path:
    """Resolve a restricted output strictly beneath results/private/."""
    logical_root = paths.results_private
    if logical_root.is_symlink():
        raise PrivacyViolationError(
            f"Private output root is a symlink and cannot be trusted: {logical_root}"
        )
    return _resolve_contained_output_path(logical_root, *parts, context="Private output")


def public_output_path(paths: ProjectPaths, *parts: str) -> Path:
    """Resolve a public output strictly beneath results/ outside private/raw."""
    results_root = paths.results_dir.expanduser()
    if not results_root.is_absolute():
        results_root = results_root.absolute()
    if results_root.is_symlink():
        results_root = results_root.resolve()
    else:
        results_root = results_root.parent.resolve(strict=False) / results_root.name
    target = _resolve_contained_output_path(
        results_root,
        *parts,
        context="Public output",
        forbidden_segments=_FORBIDDEN_PUBLIC_SEGMENTS,
    )
    # Reject resolved targets inside logical or resolved restricted roots even
    # when reached through a chain of symbolic links whose names are innocent.
    for restricted_name in ("private", "raw"):
        logical_restricted_root = results_root / restricted_name
        restricted_roots = {
            logical_restricted_root,
            logical_restricted_root.resolve(strict=False),
        }
        for restricted_root in restricted_roots:
            if target == restricted_root or restricted_root in target.parents:
                raise PrivacyViolationError(
                    f"Public output targets restricted {restricted_name} directory: {target}"
                )
    return target


def public_outputs_for_paths(paths: ProjectPaths | None = None) -> ProjectPaths:
    return paths if paths is not None else get_paths()
