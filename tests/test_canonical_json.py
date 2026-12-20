"""Tests for the frozen canonical JSON serialization and hashing convention."""

from __future__ import annotations

import hashlib
import json

import pytest

from aes.canonical_json import (
    canonical_json_bytes,
    canonical_json_sha256,
    canonical_json_text,
    json_string_literal,
    sha256_text,
)


def test_canonical_json_text_is_sorted_compact_unicode_and_unterminated() -> None:
    value = {"z": 1, "a": {"β": "café", "aa": [1.0, None, True]}}
    serialized = canonical_json_text(value)
    assert serialized == (
        '{"a":{"aa":[1.0,null,true],"β":"café"},"z":1}'
    )
    assert "\\u" not in serialized
    assert "\n" not in serialized
    assert canonical_json_bytes(value) == serialized.encode("utf-8")
    assert not canonical_json_bytes(value).endswith(b"\n")


def test_canonical_json_hash_is_exact_sha256_and_order_invariant() -> None:
    first = {"criteria": {"Cohesion": {"5": "café"}}, "scores": [1.0, 1.5]}
    reordered = {"scores": [1.0, 1.5], "criteria": {"Cohesion": {"5": "café"}}}
    expected = hashlib.sha256(
        b'{"criteria":{"Cohesion":{"5":"caf\xc3\xa9"}},"scores":[1.0,1.5]}'
    ).hexdigest()
    assert canonical_json_sha256(first) == expected
    assert canonical_json_sha256(reordered) == expected
    assert sha256_text("caf\u00e9") == hashlib.sha256(
        "caf\u00e9".encode("utf-8")
    ).hexdigest()


def test_canonical_json_rejects_non_finite_numbers() -> None:
    for value in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            canonical_json_text(value)
        with pytest.raises(ValueError):
            canonical_json_bytes({"value": value})
        with pytest.raises(ValueError):
            canonical_json_sha256([value])


def test_json_string_literal_preserves_exact_text_roundtrip() -> None:
    text = 'Quote "x", backslash \\, newline\n, tab\t, unicode café 😀 and \r\nCRLF'
    literal = json_string_literal(text)
    assert literal.startswith('"') and literal.endswith('"')
    assert json.loads(literal) == text
    assert "\\n" in literal and '\\"' in literal
    with pytest.raises(TypeError):
        json_string_literal(123)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        sha256_text(b"bytes")  # type: ignore[arg-type]
