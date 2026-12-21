"""Atomic private file-backed storage for scoring requests and checkpoints.

Layout (strictly beneath the configured private root):

```text
<root>/<request_id>/
  request.json              identity, hashes and private prompt/config snapshot
  checkpoint.json           current lifecycle state and counters
  inflight.json             write-ahead marker for an unconfirmed backend call
  result.json               selected scoring result (written once, never replaced)
  attempts/000001.json      every backend/transport/generation attempt
```

Every JSON document is wrapped in an integrity envelope containing the SHA-256
of its canonical payload. Writes use a temporary file in the same directory,
``fsync`` and atomic ``os.replace``. Completed results and differing attempt
records are never overwritten. Public summaries contain aggregate status and
failure counts only; raw responses, prompts, essay text, quotes and generated
keys stay in private artifacts.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

from aes.canonical_json import canonical_json_sha256
from aes.config import ProjectPaths
from aes.data.privacy import PrivacyViolationError, private_output_path
from aes.scoring.identity import ScoringRequestIdentity

STORE_SCHEMA_VERSION = "aes.scoring_store.v1"
CHECKPOINT_SCHEMA_VERSION = "aes.scoring_checkpoint.v1"
_REQUEST_ID_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_ATTEMPT_FILENAME = re.compile(r"^(\d{6})\.json$")
_CHECKPOINT_STATUSES = frozenset(
    {"in_progress", "completed", "failed", "interrupted"}
)


class ScoringStorageError(RuntimeError):
    """Base error for invalid or conflicting private scoring storage."""


class StorageConflictError(ScoringStorageError):
    """Raised when a write would overwrite a differing immutable artifact."""


class CorruptedArtifactError(ScoringStorageError):
    """Raised when integrity verification or schema checks fail."""


class CorruptedCheckpointError(CorruptedArtifactError):
    """Raised when a checkpoint is corrupted or inconsistent with attempts."""


class MissingCheckpointError(CorruptedCheckpointError):
    """Raised when request state exists but its checkpoint is missing."""


class ConfigurationMismatchError(ScoringStorageError):
    """Raised when resume inputs disagree with the stored request identity."""


class AmbiguousRequestError(ScoringStorageError):
    """Raised for an in-flight call whose completion status is unknown."""


def _validate_request_id(request_id: str) -> str:
    if not isinstance(request_id, str) or not _REQUEST_ID_PATTERN.fullmatch(
        request_id
    ):
        raise PrivacyViolationError(
            "request_id must be a lowercase 64-character hex SHA-256"
        )
    return request_id


def _envelope(kind: str, request_id: str, payload: Mapping[str, Any]) -> dict[str, Any]:
    plain_payload = dict(payload)
    return {
        "store_schema_version": STORE_SCHEMA_VERSION,
        "kind": kind,
        "request_id": request_id,
        "payload_sha256": canonical_json_sha256(plain_payload),
        "payload": plain_payload,
    }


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


def _read_envelope(path: Path, *, expected_kind: str) -> dict[str, Any]:
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise CorruptedArtifactError(
            f"Unable to read scoring artifact {path.name}"
        ) from exc
    try:
        envelope = json.loads(raw)
    except (json.JSONDecodeError, ValueError) as exc:
        raise CorruptedArtifactError(
            f"Scoring artifact {path.name} is not valid JSON"
        ) from exc
    if not isinstance(envelope, dict):
        raise CorruptedArtifactError(
            f"Scoring artifact {path.name} must be a JSON object"
        )
    if envelope.get("store_schema_version") != STORE_SCHEMA_VERSION:
        raise CorruptedArtifactError(
            f"Scoring artifact {path.name} has an unexpected store schema version"
        )
    if envelope.get("kind") != expected_kind:
        raise CorruptedArtifactError(
            f"Scoring artifact {path.name} has an unexpected document kind"
        )
    payload = envelope.get("payload")
    digest = envelope.get("payload_sha256")
    if not isinstance(payload, dict) or not isinstance(digest, str):
        raise CorruptedArtifactError(
            f"Scoring artifact {path.name} is missing payload or digest"
        )
    try:
        actual = canonical_json_sha256(payload)
    except (TypeError, ValueError) as exc:
        raise CorruptedArtifactError(
            f"Scoring artifact {path.name} payload is not canonicalizable"
        ) from exc
    if actual != digest:
        raise CorruptedArtifactError(
            f"Scoring artifact {path.name} failed SHA-256 integrity verification"
        )
    return envelope


def _write_document(
    path: Path,
    *,
    kind: str,
    request_id: str,
    payload: Mapping[str, Any],
    replace: bool,
    error_type: type[ScoringStorageError] = StorageConflictError,
) -> Path:
    envelope = _envelope(kind, request_id, payload)
    if path.exists():
        existing = _read_envelope(path, expected_kind=kind)
        if existing == envelope:
            return path
        if not replace:
            raise error_type(
                f"Refusing to overwrite existing {kind} artifact at a private path"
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


class ScoringResultStore:
    """Private, atomic, integrity-checked scoring artifact store."""

    def __init__(self, root: str | Path, *, private_root: bool = True) -> None:
        root_path = Path(root).expanduser()
        if root_path.is_symlink():
            raise PrivacyViolationError(
                "Scoring store root must not be a symbolic link"
            )
        self.root = root_path.resolve(strict=False)
        self.private_root = private_root

    @classmethod
    def for_project(
        cls,
        paths: ProjectPaths,
        *parts: str,
    ) -> "ScoringResultStore":
        """Bind the store strictly beneath the project's results/private tree."""
        root = private_output_path(paths, "scoring", *parts)
        return cls(root, private_root=True)

    def _request_dir(self, request_id: str) -> Path:
        request_id = _validate_request_id(request_id)
        candidate = self.root / request_id
        if candidate.is_symlink():
            raise PrivacyViolationError(
                "Request directory must not be a symbolic link"
            )
        resolved = candidate.resolve(strict=False)
        if resolved != self.root and self.root not in resolved.parents:
            raise PrivacyViolationError(
                "Request directory escapes the private scoring root"
            )
        if resolved != candidate:
            raise PrivacyViolationError(
                "Request path resolves outside its contained directory"
            )
        return candidate

    def _contained_path(self, request_id: str, *parts: str) -> Path:
        base = self._request_dir(request_id)
        target = base.joinpath(*parts)
        resolved = target.resolve(strict=False)
        if resolved != self.root and self.root not in resolved.parents:
            raise PrivacyViolationError(
                "Scoring artifact path escapes the private scoring root"
            )
        return target

    def request_exists(self, request_id: str) -> bool:
        return self._request_dir(request_id).is_dir()

    def initialize_request(
        self,
        identity: ScoringRequestIdentity,
        manifest: Mapping[str, Any],
    ) -> Path:
        identity.verify()
        request_id = identity.request_id
        base = self._request_dir(request_id)
        base.mkdir(parents=True, exist_ok=True)
        payload = dict(manifest)
        payload["identity"] = identity.to_dict()
        path = self._contained_path(request_id, "request.json")
        return _write_document(
            path,
            kind="request",
            request_id=request_id,
            payload=payload,
            replace=False,
            error_type=ConfigurationMismatchError,
        )

    def load_request(self, request_id: str) -> dict[str, Any] | None:
        path = self._contained_path(request_id, "request.json")
        if not path.exists():
            return None
        envelope = _read_envelope(path, expected_kind="request")
        if envelope.get("request_id") != request_id:
            raise CorruptedArtifactError(
                "Request manifest request_id does not match its directory"
            )
        return dict(envelope["payload"])

    def _checkpoint_path(self, request_id: str) -> Path:
        return self._contained_path(request_id, "checkpoint.json")

    def validate_checkpoint_payload(
        self, request_id: str, payload: Mapping[str, Any]
    ) -> None:
        if payload.get("schema_version") != CHECKPOINT_SCHEMA_VERSION:
            raise CorruptedCheckpointError(
                "Checkpoint schema_version is missing or invalid"
            )
        if payload.get("request_id") != request_id:
            raise CorruptedCheckpointError(
                "Checkpoint request_id does not match its directory"
            )
        status = payload.get("status")
        if status not in _CHECKPOINT_STATUSES:
            raise CorruptedCheckpointError(f"Unknown checkpoint status: {status!r}")
        if not isinstance(payload.get("completed"), bool):
            raise CorruptedCheckpointError("Checkpoint completed flag must be boolean")
        if payload["completed"] and status != "completed":
            raise CorruptedCheckpointError(
                "Completed checkpoint must have completed status"
            )
        if status == "completed" and not payload["completed"]:
            raise CorruptedCheckpointError(
                "Completed status requires completed=true"
            )
        for counter in (
            "backend_call_count",
            "transport_retry_count",
            "regeneration_count",
            "attempt_count",
        ):
            value = payload.get(counter)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise CorruptedCheckpointError(
                    f"Checkpoint counter {counter} must be a nonnegative integer"
                )
        selected = payload.get("selected_attempt")
        if selected is not None and (
            isinstance(selected, bool) or not isinstance(selected, int) or selected < 1
        ):
            raise CorruptedCheckpointError(
                "Checkpoint selected_attempt must be a positive integer or null"
            )
        if payload["completed"] and selected is None:
            raise CorruptedCheckpointError(
                "Completed checkpoint requires selected_attempt"
            )
        selected_generation = payload.get("selected_generation_attempt")
        if selected_generation is not None and (
            isinstance(selected_generation, bool)
            or not isinstance(selected_generation, int)
            or selected_generation < 1
        ):
            raise CorruptedCheckpointError(
                "Checkpoint selected_generation_attempt must be positive or null"
            )
        if payload["completed"] and selected_generation is None:
            raise CorruptedCheckpointError(
                "Completed checkpoint requires selected_generation_attempt"
            )
        for field in ("terminal_failure_code", "terminal_failure_kind"):
            if payload.get(field) is not None and not isinstance(
                payload[field], str
            ):
                raise CorruptedCheckpointError(
                    f"Checkpoint {field} must be a string or null"
                )
        for label, minimum in (
            ("run_start_attempt_number", 1),
            ("ambiguous_restart_count", 0),
            ("last_generation_attempt", 0),
        ):
            if label in payload:
                value = payload[label]
                if (
                    isinstance(value, bool)
                    or not isinstance(value, int)
                    or value < minimum
                ):
                    raise CorruptedCheckpointError(
                        f"Checkpoint {label} must be an integer >= {minimum}"
                    )

    def load_checkpoint(self, request_id: str) -> dict[str, Any] | None:
        base = self._request_dir(request_id)
        if not base.exists():
            return None
        path = self._checkpoint_path(request_id)
        if not path.exists():
            raise MissingCheckpointError(
                "Request directory exists but checkpoint.json is missing"
            )
        envelope = _read_envelope(path, expected_kind="checkpoint")
        if envelope.get("request_id") != request_id:
            raise CorruptedCheckpointError(
                "Checkpoint request_id does not match its directory"
            )
        payload = dict(envelope["payload"])
        self.validate_checkpoint_payload(request_id, payload)
        return payload

    def write_checkpoint(
        self,
        request_id: str,
        payload: Mapping[str, Any],
    ) -> Path:
        self.validate_checkpoint_payload(request_id, payload)
        path = self._checkpoint_path(request_id)
        if path.exists():
            existing_envelope = _read_envelope(path, expected_kind="checkpoint")
            existing = existing_envelope["payload"]
            if existing.get("status") == "completed" and existing != dict(payload):
                raise StorageConflictError(
                    "Refusing to modify a completed request checkpoint"
                )
        return _write_document(
            path,
            kind="checkpoint",
            request_id=request_id,
            payload=payload,
            replace=True,
            error_type=StorageConflictError,
        )

    def verify_checkpoint_integrity(self, request_id: str) -> dict[str, Any]:
        checkpoint = self.load_checkpoint(request_id)
        if checkpoint is None:
            raise MissingCheckpointError("Request checkpoint is missing")
        attempts = self.load_attempts(request_id)
        if len(attempts) != checkpoint["attempt_count"]:
            raise CorruptedCheckpointError(
                "Checkpoint attempt_count does not match persisted attempts"
            )
        if checkpoint["status"] == "completed":
            result = self.load_result(request_id)
            if result.get("request_id") != request_id:
                raise CorruptedCheckpointError(
                    "Stored result request_id does not match request"
                )
            selected = checkpoint["selected_attempt"]
            attempt_numbers = {attempt.get("attempt_number") for attempt in attempts}
            if selected not in attempt_numbers:
                raise CorruptedCheckpointError(
                    "Checkpoint selected_attempt is absent from persisted attempts"
                )
        return checkpoint

    def attempt_path(self, request_id: str, attempt_number: int) -> Path:
        if (
            isinstance(attempt_number, bool)
            or not isinstance(attempt_number, int)
            or attempt_number < 1
        ):
            raise ValueError("attempt_number must be a positive integer")
        return self._contained_path(
            request_id, "attempts", f"{attempt_number:06d}.json"
        )

    def write_attempt(
        self,
        request_id: str,
        attempt_number: int,
        payload: Mapping[str, Any],
    ) -> Path:
        body = dict(payload)
        if body.get("attempt_number") != attempt_number:
            raise ValueError("attempt payload number must match its filename")
        path = self.attempt_path(request_id, attempt_number)
        return _write_document(
            path,
            kind="attempt",
            request_id=request_id,
            payload=body,
            replace=False,
            error_type=StorageConflictError,
        )

    def load_attempt(self, request_id: str, attempt_number: int) -> dict[str, Any]:
        path = self.attempt_path(request_id, attempt_number)
        if not path.exists():
            raise CorruptedCheckpointError(
                f"Persisted attempt {attempt_number} is missing"
            )
        envelope = _read_envelope(path, expected_kind="attempt")
        if envelope.get("request_id") != request_id:
            raise CorruptedArtifactError(
                "Attempt request_id does not match its directory"
            )
        return dict(envelope["payload"])

    def load_attempts(self, request_id: str) -> list[dict[str, Any]]:
        attempts_dir = self._contained_path(request_id, "attempts")
        if not attempts_dir.exists():
            return []
        numbers: list[int] = []
        for path in attempts_dir.iterdir():
            if path.name.startswith(".tmp-"):
                continue
            match = _ATTEMPT_FILENAME.fullmatch(path.name)
            if match is None:
                raise CorruptedCheckpointError(
                    "Unexpected file in private attempts directory"
                )
            numbers.append(int(match.group(1)))
        numbers.sort()
        if numbers and numbers != list(range(1, len(numbers) + 1)):
            raise CorruptedCheckpointError(
                "Persisted attempt files are not contiguous from 1"
            )
        return [self.load_attempt(request_id, number) for number in numbers]

    def write_inflight(self, request_id: str, payload: Mapping[str, Any]) -> Path:
        path = self._contained_path(request_id, "inflight.json")
        return _write_document(
            path,
            kind="inflight",
            request_id=request_id,
            payload=payload,
            replace=True,
        )

    def load_inflight(self, request_id: str) -> dict[str, Any] | None:
        path = self._contained_path(request_id, "inflight.json")
        if not path.exists():
            return None
        envelope = _read_envelope(path, expected_kind="inflight")
        if envelope.get("request_id") != request_id:
            raise CorruptedArtifactError(
                "Inflight marker request_id does not match its directory"
            )
        return dict(envelope["payload"])

    def clear_inflight(self, request_id: str) -> None:
        path = self._contained_path(request_id, "inflight.json")
        try:
            path.unlink()
        except FileNotFoundError:
            return
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)

    def archive_inflight(
        self, request_id: str, payload: Mapping[str, Any]
    ) -> Path:
        """Preserve an explicitly abandoned ambiguous in-flight marker."""
        archive_dir = self._contained_path(request_id, "ambiguous")
        archive_dir.mkdir(parents=True, exist_ok=True)
        sequence = 1
        while True:
            candidate = archive_dir / f"{sequence:06d}.json"
            if not candidate.exists():
                break
            sequence += 1
        return _write_document(
            candidate,
            kind="ambiguous_inflight",
            request_id=request_id,
            payload=dict(payload),
            replace=False,
            error_type=StorageConflictError,
        )

    def load_archived_inflight(self, request_id: str) -> list[dict[str, Any]]:
        archive_dir = self._contained_path(request_id, "ambiguous")
        if not archive_dir.exists():
            return []
        entries: list[dict[str, Any]] = []
        for path in sorted(archive_dir.iterdir()):
            if path.name.startswith(".tmp-"):
                continue
            if not re.fullmatch(r"\d{6}\.json", path.name):
                raise CorruptedArtifactError(
                    "Unexpected file in archived ambiguous-attempt directory"
                )
            envelope = _read_envelope(
                path, expected_kind="ambiguous_inflight"
            )
            entries.append(dict(envelope["payload"]))
        return entries

    def write_result(self, request_id: str, payload: Mapping[str, Any]) -> Path:
        path = self._contained_path(request_id, "result.json")
        return _write_document(
            path,
            kind="result",
            request_id=request_id,
            payload=payload,
            replace=False,
            error_type=StorageConflictError,
        )

    def load_result(self, request_id: str) -> dict[str, Any]:
        path = self._contained_path(request_id, "result.json")
        if not path.exists():
            raise CorruptedCheckpointError("Stored result is missing")
        envelope = _read_envelope(path, expected_kind="result")
        if envelope.get("request_id") != request_id:
            raise CorruptedArtifactError(
                "Result request_id does not match its directory"
            )
        return dict(envelope["payload"])

    def list_request_ids(self) -> list[str]:
        if not self.root.exists():
            return []
        identifiers: list[str] = []
        for path in self.root.iterdir():
            if path.is_dir() and _REQUEST_ID_PATTERN.fullmatch(path.name):
                identifiers.append(path.name)
        identifiers.sort()
        return identifiers

    def public_summary(self, request_id: str) -> dict[str, Any]:
        """Aggregate-only status summary; never includes text or scores."""
        checkpoint = self.load_checkpoint(request_id)
        if checkpoint is None:
            raise MissingCheckpointError("Request checkpoint is missing")
        attempts = self.load_attempts(request_id)
        status_counts: dict[str, int] = {}
        failure_code_counts: dict[str, int] = {}
        for attempt in attempts:
            response = attempt.get("backend_response") or {}
            status = str(response.get("status", "unknown"))
            status_counts[status] = status_counts.get(status, 0) + 1
            failure = response.get("failure")
            if isinstance(failure, Mapping):
                code = str(failure.get("code", "unknown"))
                failure_code_counts[code] = failure_code_counts.get(code, 0) + 1
        return {
            "request_id": request_id,
            "status": checkpoint["status"],
            "completed": checkpoint["completed"],
            "selected_attempt": checkpoint.get("selected_attempt"),
            "backend_call_count": checkpoint["backend_call_count"],
            "transport_retry_count": checkpoint["transport_retry_count"],
            "regeneration_count": checkpoint["regeneration_count"],
            "attempt_status_counts": dict(sorted(status_counts.items())),
            "failure_code_counts": dict(sorted(failure_code_counts.items())),
        }

    def aggregate_public_summary(self, request_ids: Sequence[str]) -> dict[str, Any]:
        """Aggregate only counts across multiple requests."""
        statuses: dict[str, int] = {}
        failure_codes: dict[str, int] = {}
        status_counts: dict[str, int] = {}
        totals = {
            "request_count": 0,
            "completed_count": 0,
            "backend_call_count": 0,
            "transport_retry_count": 0,
            "regeneration_count": 0,
        }
        for request_id in request_ids:
            summary = self.public_summary(request_id)
            totals["request_count"] += 1
            totals["completed_count"] += int(bool(summary["completed"]))
            totals["backend_call_count"] += summary["backend_call_count"]
            totals["transport_retry_count"] += summary["transport_retry_count"]
            totals["regeneration_count"] += summary["regeneration_count"]
            status = summary["status"]
            statuses[status] = statuses.get(status, 0) + 1
            for key, value in summary["attempt_status_counts"].items():
                status_counts[key] = status_counts.get(key, 0) + value
            for key, value in summary["failure_code_counts"].items():
                failure_codes[key] = failure_codes.get(key, 0) + value
        return {
            **totals,
            "status_counts": dict(sorted(statuses.items())),
            "attempt_status_counts": dict(sorted(status_counts.items())),
            "failure_code_counts": dict(sorted(failure_codes.items())),
        }
