"""Private crash-safe benchmark checkpoint storage.

Request-level scoring artifacts continue to use the existing T03
``ScoringResultStore`` and ``ScoringOrchestrator``. This module stores only
benchmark control state beneath an explicitly configured private root:

- worker manifest and final runtime/inference summary;
- per-batch ``inflight`` write-ahead marker;
- staged raw batch responses after the real batch call returns and before
  replay/validation/persistence finishes;
- completed cell metrics;
- explicitly abandoned ambiguous inflight markers.

Every document is written with a same-directory temporary file, ``fsync``,
atomic replace and a canonical SHA-256 integrity envelope. Raw model responses
remain private and are never copied into the public aggregate.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Mapping

from aes.canonical_json import canonical_json_sha256

BENCHMARK_STATE_SCHEMA_VERSION = "aes.benchmark_state.v1"
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_SAFE_NAME = re.compile(r"^[A-Za-z0-9_.-]+$")


class BenchmarkStateError(RuntimeError):
    """Base class for benchmark checkpoint failures."""


class BenchmarkStateConflictError(BenchmarkStateError):
    """Raised when an immutable checkpoint artifact would be replaced."""


class BenchmarkStateCorruptionError(BenchmarkStateError):
    """Raised on invalid benchmark state structure or integrity failure."""


class BenchmarkAmbiguousRecoveryError(BenchmarkStateError):
    """A batch backend call has unknown completion and needs explicit handling."""


def validate_safe_component(value: str, label: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or not _SAFE_NAME.fullmatch(value)
        or value in {".", ".."}
    ):
        raise ValueError(
            f"{label} must contain only letters, digits, dot, underscore or hyphen"
        )
    return value


def validate_cell_id(value: str) -> str:
    if not isinstance(value, str) or not _HEX64.fullmatch(value):
        raise ValueError("cell_id must be a lowercase 64-character hex SHA-256")
    return value


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=".tmp-", suffix=".json"
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except BaseException:
        try:
            temporary_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


class BenchmarkStateStore:
    """Atomic integrity-checked JSON documents under one private worker root."""

    def __init__(self, root: str | Path) -> None:
        root_path = Path(root).expanduser()
        if root_path.is_symlink():
            raise BenchmarkStateError("Benchmark state root must not be a symlink")
        self.root = root_path.resolve(strict=False)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, parts: tuple[str, ...]) -> Path:
        if not parts:
            raise ValueError("at least one path component is required")
        current = self.root
        for part in parts:
            if (
                not isinstance(part, str)
                or not part
                or Path(part).is_absolute()
                or any(segment in {"..", "."} for segment in Path(part).parts)
            ):
                raise ValueError("unsafe benchmark state path component")
            current = current / part
        resolved = current.resolve(strict=False)
        if resolved != self.root and self.root not in resolved.parents:
            raise BenchmarkStateError("Benchmark state path escapes private root")
        return current

    def _read(self, path: Path, *, expected_kind: str) -> dict[str, Any]:
        try:
            raw = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise BenchmarkStateCorruptionError(
                f"Unable to read benchmark state {path.name}"
            ) from exc
        try:
            envelope = json.loads(raw)
        except (json.JSONDecodeError, ValueError) as exc:
            raise BenchmarkStateCorruptionError(
                f"Benchmark state {path.name} is not valid JSON"
            ) from exc
        if not isinstance(envelope, dict):
            raise BenchmarkStateCorruptionError("Benchmark state document must be an object")
        if envelope.get("schema_version") != BENCHMARK_STATE_SCHEMA_VERSION:
            raise BenchmarkStateCorruptionError("Unexpected benchmark state schema version")
        if envelope.get("kind") != expected_kind:
            raise BenchmarkStateCorruptionError("Unexpected benchmark state document kind")
        payload = envelope.get("payload")
        digest = envelope.get("payload_sha256")
        if not isinstance(payload, dict):
            raise BenchmarkStateCorruptionError("Benchmark state payload must be an object")
        if not isinstance(digest, str) or canonical_json_sha256(payload) != digest:
            raise BenchmarkStateCorruptionError(
                f"Benchmark state {path.name} failed integrity verification"
            )
        return payload

    def _write(
        self,
        path: Path,
        *,
        kind: str,
        payload: Mapping[str, Any],
        immutable: bool,
    ) -> Path:
        plain = dict(payload)
        envelope = {
            "schema_version": BENCHMARK_STATE_SCHEMA_VERSION,
            "kind": kind,
            "payload_sha256": canonical_json_sha256(plain),
            "payload": plain,
        }
        if path.exists():
            existing = self._read(path, expected_kind=kind)
            if existing == plain:
                return path
            if immutable:
                raise BenchmarkStateConflictError(
                    f"Refusing to overwrite immutable benchmark artifact {path.name}"
                )
        text = (
            json.dumps(
                envelope,
                ensure_ascii=False,
                sort_keys=True,
                indent=2,
                allow_nan=False,
            )
            + "\n"
        )
        _atomic_write_text(path, text)
        return path

    def exists(self, *parts: str) -> bool:
        return self._path(tuple(parts)).is_file()

    def read_document(self, kind: str, *parts: str) -> dict[str, Any] | None:
        path = self._path(tuple(parts))
        if not path.exists():
            return None
        return self._read(path, expected_kind=kind)

    def write_document(
        self,
        kind: str,
        parts: tuple[str, ...],
        payload: Mapping[str, Any],
        *,
        immutable: bool = False,
    ) -> Path:
        path = self._path(parts)
        return self._write(path, kind=kind, payload=payload, immutable=immutable)

    # Worker-level documents ------------------------------------------------
    def write_manifest(self, payload: Mapping[str, Any]) -> Path:
        return self.write_document(
            "worker_manifest",
            ("worker_manifest.json",),
            payload,
            immutable=True,
        )

    def load_manifest(self) -> dict[str, Any] | None:
        return self.read_document("worker_manifest", "worker_manifest.json")

    def write_summary(self, payload: Mapping[str, Any]) -> Path:
        return self.write_document(
            "worker_summary",
            ("worker_summary.json",),
            payload,
            immutable=False,
        )

    def load_summary(self) -> dict[str, Any] | None:
        return self.read_document("worker_summary", "worker_summary.json")

    # Cell-level documents --------------------------------------------------
    def _cell_dir_parts(self, cell_id: str) -> tuple[str, ...]:
        validate_cell_id(cell_id)
        return ("cells", cell_id)

    def load_cell_result(self, cell_id: str) -> dict[str, Any] | None:
        return self.read_document(
            "cell_result", *self._cell_dir_parts(cell_id), "result.json"
        )

    def write_cell_result(
        self, cell_id: str, payload: Mapping[str, Any]
    ) -> Path:
        return self.write_document(
            "cell_result",
            (*self._cell_dir_parts(cell_id), "result.json"),
            payload,
            immutable=True,
        )

    def load_cell_inflight(self, cell_id: str) -> dict[str, Any] | None:
        return self.read_document(
            "cell_inflight", *self._cell_dir_parts(cell_id), "inflight.json"
        )

    def write_cell_inflight(
        self, cell_id: str, payload: Mapping[str, Any]
    ) -> Path:
        return self.write_document(
            "cell_inflight",
            (*self._cell_dir_parts(cell_id), "inflight.json"),
            payload,
            immutable=False,
        )

    def clear_cell_inflight(self, cell_id: str) -> None:
        path = self._path(
            (*self._cell_dir_parts(cell_id), "inflight.json")
        )
        try:
            path.unlink()
        except FileNotFoundError:
            return
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)

    def load_cell_responses(self, cell_id: str) -> dict[str, Any] | None:
        return self.read_document(
            "cell_responses", *self._cell_dir_parts(cell_id), "responses.json"
        )

    def write_cell_responses(
        self, cell_id: str, payload: Mapping[str, Any]
    ) -> Path:
        return self.write_document(
            "cell_responses",
            (*self._cell_dir_parts(cell_id), "responses.json"),
            payload,
            immutable=True,
        )

    def clear_cell_responses(self, cell_id: str) -> None:
        path = self._path(
            (*self._cell_dir_parts(cell_id), "responses.json")
        )
        try:
            path.unlink()
        except FileNotFoundError:
            return
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)

    def archive_cell_inflight(
        self, cell_id: str, payload: Mapping[str, Any]
    ) -> Path:
        base = self._path((*self._cell_dir_parts(cell_id), "ambiguous"))
        base.mkdir(parents=True, exist_ok=True)
        sequence = 1
        while (base / f"{sequence:06d}.json").exists():
            sequence += 1
        return self.write_document(
            "ambiguous_cell_inflight",
            (*self._cell_dir_parts(cell_id), "ambiguous", f"{sequence:06d}.json"),
            payload,
            immutable=True,
        )

    def load_archived_inflights(self, cell_id: str) -> list[dict[str, Any]]:
        base = self._path((*self._cell_dir_parts(cell_id), "ambiguous"))
        if not base.is_dir():
            return []
        archived: list[dict[str, Any]] = []
        for path in sorted(base.iterdir()):
            if path.name.startswith(".tmp-"):
                continue
            if not re.fullmatch(r"\d{6}\.json", path.name):
                raise BenchmarkStateCorruptionError(
                    "Unexpected file in benchmark ambiguous directory"
                )
            archived.append(self._read(path, expected_kind="ambiguous_cell_inflight"))
        return archived

    def load_cell_request_record(
        self, cell_id: str, request_id: str
    ) -> dict[str, Any] | None:
        validate_cell_id(cell_id)
        validate_cell_id(request_id)
        return self.read_document(
            "cell_request_record",
            *self._cell_dir_parts(cell_id),
            "requests",
            f"{request_id}.json",
        )

    def write_cell_request_record(
        self,
        cell_id: str,
        request_id: str,
        payload: Mapping[str, Any],
    ) -> Path:
        validate_cell_id(cell_id)
        validate_cell_id(request_id)
        return self.write_document(
            "cell_request_record",
            (*self._cell_dir_parts(cell_id), "requests", f"{request_id}.json"),
            payload,
            immutable=True,
        )

    def clear_cell_request_records(self, cell_id: str) -> None:
        validate_cell_id(cell_id)
        directory = self._path((*self._cell_dir_parts(cell_id), "requests"))
        if not directory.exists():
            return
        for path in sorted(directory.iterdir()):
            if path.name.startswith(".tmp-"):
                try:
                    path.unlink()
                except FileNotFoundError:
                    pass
                continue
            if not re.fullmatch(r"[0-9a-f]{64}\.json", path.name):
                raise BenchmarkStateCorruptionError(
                    "Unexpected file in benchmark per-request record directory"
                )
            path.unlink()
        try:
            directory.rmdir()
        except OSError:
            pass
        directory_fd = os.open(directory.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)

    def list_completed_cell_ids(self) -> list[str]:
        cells_dir = self.root / "cells"
        if not cells_dir.is_dir():
            return []
        completed: list[str] = []
        for path in sorted(cells_dir.iterdir()):
            if not path.is_dir() or not _HEX64.fullmatch(path.name):
                continue
            if (path / "result.json").is_file():
                completed.append(path.name)
        return completed

    def load_all_cell_results(self) -> dict[str, dict[str, Any]]:
        results: dict[str, dict[str, Any]] = {}
        for cell_id in self.list_completed_cell_ids():
            result = self.load_cell_result(cell_id)
            if result is None:
                raise BenchmarkStateCorruptionError(
                    "Completed benchmark cell lost its result document"
                )
            results[cell_id] = result
        return results
