"""Stable canonical JSON serialization and SHA-256 hashing helpers.

Stable serialization convention used by T02 (and future stages):

- UTF-8 bytes, no BOM and no trailing newline.
- ``json.dumps`` with ``sort_keys=True``, ``separators=(",", ":")``,
  ``ensure_ascii=False`` and ``allow_nan=False``.
- Hashes of structured objects are SHA-256 over those exact canonical UTF-8
  bytes. Hashes of literal template/instruction strings are SHA-256 over their
  exact UTF-8 bytes without added whitespace or newline.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any


def canonical_json_text(value: Any) -> str:
    """Serialize a JSON-compatible value using the frozen canonical convention."""
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def canonical_json_bytes(value: Any) -> bytes:
    """Return canonical JSON encoded as UTF-8 bytes without trailing newline."""
    return canonical_json_text(value).encode("utf-8")


def canonical_json_sha256(value: Any) -> str:
    """Return SHA-256 of the canonical UTF-8 JSON bytes of ``value``."""
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def sha256_text(text: str) -> str:
    """Return SHA-256 of exact UTF-8 text bytes (no normalization)."""
    if not isinstance(text, str):
        raise TypeError("sha256_text expects a string")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def json_string_literal(text: str) -> str:
    """Serialize an untrusted string as a quoted JSON string literal."""
    if not isinstance(text, str):
        raise TypeError("json_string_literal expects a string")
    return json.dumps(text, ensure_ascii=False)
