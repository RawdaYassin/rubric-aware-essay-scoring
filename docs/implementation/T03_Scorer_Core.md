# T03 — Deterministic Scorer Core, Orchestration and Persistent Checkpointing

**Status:** T03 scoring infrastructure complete and validated on 21 December 2026 (Cairo), building on the initial T03 core and the two mandatory T02 regression corrections.

**Boundary:** This task implements scoring configuration identity, hardened numeric/privacy-safe response parsing and validation, result schema and score/auxiliary failure separation, a model-independent inference backend contract with deterministic mock backends, deterministic request identity, end-to-end scoring orchestration for all three experimental conditions, bounded transport retries and at-most-one identical-prompt regeneration, atomic private file-backed persistence and checkpoint/resume with explicit ambiguous-in-flight handling. No actual model inference, real model adapter, API call, download, GPU benchmark, pilot, power simulation, response generation or held-out evaluation was run. Only synthetic essays/responses and deterministic mocks were used. Prompt wording, canonical rubric content, preregistered mapping, hypotheses and `config/protocol.initial.json` are unchanged.

This document supplements the methodological sources of truth in `docs/03`–`docs/11`. Operational choices are recorded in `docs/Protocol_Amendments.md`.

## 1. Mandatory T02 regression corrections

Two independent findings were fixed in separate commits before T03:

1. **`d675dc3` — `fix: enforce experimental condition payload integrity`**
   - `src/aes/rubrics/conditions.py` binds each condition to its verified canonical payload SHA-256, validates the canonical rubric and preregistered shuffle mapping, and verifies deterministic regeneration plus expected-versus-actual hashes.
   - Official public bindings remain the T02 values: canonical rubric `889e17b7...cd977b`; full `9d5344be...32f2d1`; names `55099b61...02f46e8`; shuffled `021a3241...e26d9`. No rubric text, mapping or prompt wording changed.
   - `build_prompt` fails closed when a structurally valid payload is bound to the wrong condition (for example shuffled substituted as full) or when any descriptor block is modified.
   - Regression tests cover full/shuffled substitution, names/full substitution, modified full/shuffled descriptors, canonical-hash mismatch, expected-hash mismatch and substituted-payload rejection.
2. **`8c4fa1f` — `fix: prevent public output access to restricted directories`**
   - `public_output_path` validates resolved path components and rejects targets inside both `results/raw/` and `results/private/`, including direct and indirect symbolic-link chains and links to nested restricted subdirectories.
   - Regression tests cover a symlink pointing to `results/raw/`, an indirect symlink chain into `results/raw/`, an indirect chain into `results/private/`, a nested restricted symlink and normal public resolution.

Both fixes were verified against all existing T01/T02 unit and local-corpus integration tests before T03 work began.

## 2. T03 components and repository layout

| Area | Files | Responsibility |
|---|---|---|
| Configuration identity | `src/aes/scoring/config.py` | `ScoringConfiguration`, canonical rubric/condition/mapping/prompt/response-contract bindings, configuration SHA-256, expected/actual validation |
| Parser/validator | `src/aes/scoring/parser.py` | Deterministic single-JSON-object extraction, optional one-fence removal, strict schema/score/confidence/justification/quote validation, overflow/non-finite-safe numeric parsing, exact vs normalized quote diagnostics, sanitized public failure messages with private details |
| Result schema/failures | `src/aes/scoring/result.py` | Frozen result/failure/quote records, separate score/auxiliary/format/evidence flags, regeneration vs transport retry classification, private failure details, privacy-safe public serialization and aggregate summaries |
| Core/selection policy | `src/aes/scoring/core.py` | Pre-scoring configuration and payload-hash check, eligibility/retry checks, first-eligible attempt selection retaining all attempt diagnostics |
| Backend contract | `src/aes/backends/base.py` | `InferenceBackend` protocol, structured `BackendRequest`/`BackendResponse`, immutable `ModelIdentity`, `GenerationConfig` with effective-config hash, five outcome statuses and structured failure classes |
| Deterministic mocks | `src/aes/backends/mock.py` | `ScriptedMockBackend` and `StaticMockBackend`; no network, model loading, GPU or provider SDK |
| Request identity | `src/aes/scoring/identity.py` | Deterministic request ID over all data/model/condition/repeat/config/prompt inputs; verification and distinctness helpers |
| Orchestration/retry | `src/aes/scoring/orchestrator.py` | Verified condition/config/prompt preparation before backend, common three-condition workflow, bounded transport retries with injectable backoff, at-most-one identical-prompt regeneration, separate counters, checkpoint/recovery state machine, public/private execution views |
| Private persistence | `src/aes/scoring/storage.py` | File-backed private store, integrity-envelope JSON, atomic writes, immutable artifacts/no overwrite, containment checks, checkpoint/attempt/manifest validation, ambiguous-marker archival, public aggregate summaries |
| Package exports | `src/aes/scoring/__init__.py`, `src/aes/backends/__init__.py` | Public scoring and backend APIs |
| Tests | `tests/test_scorer_core.py`, `tests/test_scorer_hardening.py`, `tests/test_backends.py`, `tests/test_scoring_storage.py`, `tests/test_scoring_orchestration.py`, `tests/scoring_test_utils.py` | Synthetic core, numeric overflow/privacy/eligibility, backend compliance, storage/containment, orchestration/retry/identity/checkpoint-recovery tests |

No real model adapter, model dependency, CLI experiment runner or `make experiment` implementation was added; those remain T04+ work.

## 3. Scoring configuration identity

`build_scoring_configuration(canonical_rubric, payloads, mapping=...)` validates the canonical rubric and preregistered mapping, validates exact deterministic regeneration for all three conditions, and rejects expected/actual mismatches before constructing an immutable identity containing:

- `canonical_rubric_sha256`;
- `condition_payload_sha256` for `full`, `names`, `shuffled`;
- `shuffle_mapping_sha256`;
- `system_instruction_sha256`;
- `user_message_template_sha256`;
- `response_specification_sha256`.

`configuration_sha256` is canonical JSON SHA-256 over that identity. Official canonical rubric input defaults to the published official condition hashes, so substituted/modified official payloads fail closed even without explicit expected hashes. Explicit expected canonical/payload/prompt-contract hashes are also supported and checked.

- Official canonical rubric SHA-256: `889e17b7d8710d4b96f82169c719ef87bf7a12108656d780dafc9cd6c9cd977b`
- Official condition payload SHA-256: full `9d5344bebdbd6a0caf3ed53a6a3e0f7e01680b885b554911d1b5f8eec432f2d1`, names `55099b61ce9ad0236022e84d00e5efd0d661f02c3b9b79eff75c1af0602f46e8`, shuffled `021a3241bcaba8c02cf0ec345c0b7285408cf6acd6fac29a6b548a5456ee26d9`
- Preregistered mapping SHA-256: `f0449534e0eee940bdb9f4b96fbc43ad2462bf1f460ad5b67783a4c99bb4e134`
- Prompt/contract hashes: system `eb0f5776671bfdb6ffa83d463519c6034d9181fb843ef783ee590833a62461bc`, user template `cccd60ccf5b109d3d4431f74f5de4d33ec908635865f8ae9a01ea1272a23e791`, response contract `3317d5e3e4d4f2980dfee55cf0f4b4fe951b38b0d58ce9460a0dde29df46b6ff`
- Official scoring configuration identity SHA-256: `6c09455025ac59d82307a4ca61d0bea51fa100926c992ce34ce7161265a2b702`

`score_response` calls `validate_scoring_configuration` and `configuration.verify_payload(condition, rubric_payload)` before parsing response text. Orchestration also verifies the condition payload hash, rebuilt prompt payload hash and prompt-contract hashes before any backend call. Wrong-condition substitution, modified descriptor blocks, malformed/tampered configuration identity or expected/actual hash mismatch raise `RubricValidationError` and create no backend call or stored request state.

## 4. Deterministic response parsing, validation and privacy hardening

`evaluate_response` / `score_response` never repair, coerce, round or clamp model output:

- Accepts one JSON object as the whole response (surrounding whitespace allowed) or wrapped in one Markdown code fence (`json` or plain). Prose, multiple JSON values, malformed fences, duplicate keys and non-finite constants (`NaN`, `Infinity`, `-Infinity`) fail with structured parse failures.
- Numeric validation is exception-safe: raw integers beyond float range, overflowing integers/floats, non-finite values, booleans, numeric strings, out-of-grid values and off-half-point values produce structured `invalid_score` / `invalid_confidence` failures instead of raising. Private diagnostics record fixed reason tokens (`boolean`, `numeric_overflow`, `non_finite`, `non_numeric`, `off_grid`, `out_of_range`); generated values are not placed in public messages.
- Top-level object must contain only `criteria`; `Overall` or other extra top-level keys fail schema validation. `criteria` must be an object with the six canonical criterion keys; extra criteria fail and missing criteria are unavailable.
- Per criterion, required keys are exactly `score`, `confidence`, `justification`, `quotes`; extra keys fail schema. Missing required fields receive field-specific failures; extra generated key names are retained only in private failure `details`.
- Scores must be finite JSON numbers exactly on the 1.0–5.0 half-point grid. A missing/invalid score is unavailable and never imputed.
- Confidence must be a finite JSON number in `[0, 1]`; justification must be a nonempty string (the 20–40 word guidance is not a hard rejection). These remain separate auxiliary-field checks.
- Quotes must be an array of 1–2 nonempty strings. Each quote is checked by exact substring against the original decoded essay; whitespace/case-normalized matching is recorded as a diagnostic only. Exact match is required for evidence validity. Failure messages never include quote or essay text.
- Public serialization is sanitized: failure messages use fixed text, public failure records omit `details`, and public result/execution/storage views exclude justification, quote and quote-check text, prompt messages, raw response text and essay text. Private views/serializers retain full diagnostics for restricted local analysis. Synthetic privacy-canary tests cover generated top-level/criterion/field keys and values plus essay/response/justification canaries.

Result records retain all failures per top-level/criterion and expose separate flags: `score_available`, `confidence_valid`, `justification_valid`, `quotes_valid`, `format_valid`, `evidence_valid`, `fully_valid`, `all_scores_available`, `all_auxiliary_fields_valid`, `eligible_for_selection`/`score_eligible`, and `retry_eligible`. Failure categories are `parse`, `schema`, `score`, `confidence_justification`, `quote`, `transport` and `truncation`.

## 5. Eligibility, retry and attempt selection policy

**Numerical score eligibility is separate from auxiliary-field compliance.** `ScoringResult.eligible_for_selection` is true when the response parsed, `top_level_valid` is true, all six criterion scores are available grid values, and there is no parse/schema/score/truncation regeneration failure. Missing or invalid confidence, justification, quote structure or non-verbatim evidence are recorded in `all_auxiliary_fields_valid` and failure counts, but do not make an otherwise valid six-score response ineligible and never trigger regeneration. Truncated responses are unusable for selection even if partial text contains parseable scores.

| Outcome / failure class | Orchestrator action | Counter | Limit |
|---|---|---|---|
| Completed response, six scores eligible, auxiliary fields may be invalid | Select first eligible attempt, persist result, complete | none | — |
| Unparseable JSON, schema/structure violation, missing score, invalid numerical score, unusable truncation | At most one identical-prompt regeneration when budget remains; otherwise terminal failure | `regeneration_count` | 1 per request |
| Auxiliary-only failure (confidence/justification/quotes/evidence) | No regeneration; eligible scores selected | none | — |
| Transient backend/transport failure | Retry identical backend request after bounded backoff | `transport_retry_count` | 2 retries per request |
| Permanent failure | Terminal failure immediately | none | 0 retries |
| Resource failure | Terminal explicit resource failure | none | 0 retries |

Transport retries and regenerations are deliberately distinct. A transport retry reissues the same `BackendRequest` after a transient execution failure and does not parse or score a response. A regeneration is a second generation call after a completed response failed structural/numerical validation; it sends the exact same prompt messages, model identity and effective generation configuration and can occur at most once. Budgets are global per scoring request (`max_transport_retries=2`, `max_regenerations=1`, both configurable within those maxima). Backoff uses `BackoffPolicy` (deterministic exponential with a `max_seconds` cap) or an injected callable; negative/non-finite delays are rejected.

`select_first_eligible_attempt` selects the first eligible output, marks recovery when the second generation is selected, retains every attempt and partial score result, verifies contiguous attempts/configuration identity and never combines scores across attempts. Regeneration exhaustion yields an explicit failed execution with all attempts preserved. `execution.attempts` carries per-call `attempt_number`, `generation_attempt`, `is_transport_retry`, `is_regeneration`, backend response and scoring result; `ScoringResult.attempt` tracks the generation attempt number (transport retries keep the same generation number, regeneration increments it).

## 6. Model-independent backend interface

`src/aes/backends/base.py` defines the boundary between orchestration and any future inference service:

- `BackendRequest`: structured `system` and `user` `BackendMessage` objects, `ModelIdentity(model_id, revision)` requiring an immutable revision (mutable labels such as `latest`, `main`, `master`, `HEAD` are rejected), and effective `GenerationConfig`. Greedy decoding is the default; sampling-only settings (`temperature`, `top_p`) are rejected under greedy mode; `GenerationConfig.to_dict()` feeds canonical effective-config hashing. No labels, demographics, essay IDs or raw-rater information are accepted.
- `BackendResponse`: execution `status`, raw response text (success/truncation only), optional token counts, latency, finish reason, private metadata and structured `BackendFailure`; serializers separate private full data from public non-text views.
- Five outcome statuses/classes: `success`, `transient_failure` (bounded transport retry), `permanent_failure` (terminal), `truncation` (unusable output, eligible for one regeneration), `resource_failure` (explicit terminal resource failure).
- `InferenceBackend` protocol: `backend_id` plus `generate(request) -> BackendResponse`.
- `ScriptedMockBackend` consumes deterministic response/callable/exception scripts; `StaticMockBackend` returns a constant response. Both record calls/requests and perform no network or model work.

Future adapters should implement this protocol and map provider outcomes into these statuses without changing orchestration, parsing or storage logic.

## 7. Deterministic request identity

`build_scoring_request_identity` computes `request_id` as canonical JSON SHA-256 over a payload containing schema version, dataset version, essay ID, essay-text SHA-256, model ID, immutable model revision, condition, repeat number, scoring-configuration SHA-256, effective generation-configuration SHA-256 and the exact rendered prompt-message SHA-256. `essay_id` is private storage/bookkeeping identity only and is never rendered into the prompt. Changing any component produces a distinct request ID; `ScoringRequestIdentity.verify()` rejects tampered or mismatched IDs. The 64-hex request ID is validated before use as a single private-store path component.

## 8. End-to-end orchestration and data flow

`ScoringOrchestrator.execute` applies one common workflow to `full`, `names` and `shuffled`:

```text
ScoringRequest (essay text, writing prompt, condition, verified rubric payload,
                scoring config, model identity, generation config, no gold/demographics)
  -> validate scoring config + expected/actual condition payload hash
  -> deterministic prompt builder + prompt-contract hash verification
  -> deterministic request identity (essay ID kept out of prompt)
  -> verify/create private request manifest (identity + config/prompt hashes)
  -> write inflight marker + pre-call counters/checkpoint
  -> backend.generate(identical BackendRequest)
  -> persist attempt (raw response, metadata, failure/classification)
  -> deterministic parser + validation (only for success/truncation)
  -> persist scoring result/attempt + update checkpoint + clear marker
  -> decide: finalize success / regenerate once / transport retry / terminal failure
  -> atomic selected result + completed checkpoint (or failed checkpoint)
```

Every call in a request reuses the exact same `BackendRequest` object content and prompt hash; retries and regeneration are verified to have identical messages, model and generation settings. Request preparation and manifest verification happen before any backend call. Storage and execution public views expose aggregate counts/status/hashes only, with no essay ID/text, prompt text, raw response, evidence or scores.

## 9. Atomic private persistence and integrity

`ScoringResultStore` is a file-backed, no-database private store. `ScoringResultStore.for_project(paths)` roots it strictly beneath the project's Git-ignored `results/private/` tree (`results/private/scoring`).

```text
<root>/<request_id>/
  request.json              identity, hashes and private prompt/config snapshot (immutable)
  checkpoint.json           lifecycle status, counters, selection and terminal state
  inflight.json             write-ahead marker for one unconfirmed backend call
  result.json               selected scoring result (write-once, never replaced)
  attempts/000001.json      every backend/transport/regeneration attempt (write-once)
  ambiguous/000001.json     archived distinct markers from explicit ambiguous restarts
```

- Every artifact is a JSON envelope with `store_schema_version`, `kind`, `request_id`, canonical `payload_sha256` and payload; reads verify the envelope kind, request ID and payload hash and fail closed on corruption.
- Writes use a same-directory temporary file, `fsync`, atomic `os.replace` and directory `fsync`; failed replacements leave the previous artifact intact and clean temporary files.
- Identical rewrites are idempotent; differing immutable request, attempt or result writes raise `StorageConflictError`; completed checkpoints refuse modification.
- Request IDs, nested paths and symlink targets are containment-checked, rejecting traversal, malformed IDs, symlinked request directories and paths escaping the private root.
- Checkpoints validate status/completion/selection/counter fields; integrity checks compare attempt counts, attempt contiguity, selected attempt presence and stored result identity.
- Public `public_summary`/`aggregate_public_summary` contain aggregate counts only; raw responses, prompts, essay text, scores/evidence and private diagnostics stay in private artifacts.

## 10. Checkpointing, resume and ambiguous completion

- Completed requests short-circuit on resume after manifest/config/checkpoint integrity verification; the backend is never called again and the stored selected result is returned.
- Failed requests similarly short-circuit without backend calls; attempts and failure state remain preserved.
- Incomplete requests reconcile persisted attempts and checkpoint counters, including a crash after an attempt was written but before checkpoint update; a matching inflight marker whose attempt is already persisted is cleared. Missing/corrupt checkpoints, corrupted artifacts, inconsistent attempt counts/contiguity, corrupted stored results and stored-vs-resumed configuration/prompt/model/generation hash mismatches fail closed before execution.
- A surviving inflight marker without a persisted matching attempt represents an unknown-completion backend call. Default recovery refuses to guess: the checkpoint is marked `interrupted` and `AmbiguousRequestError` is raised without re-execution. Explicit `allow_ambiguous_restart=True` archives the marker under `ambiguous/`, increments `ambiguous_restart_count`, preserves consumed backend/transport/regeneration counters and budgets, resets only lifecycle selection fields, and continues within the remaining bounds.
- An abandoned regeneration consumes the single regeneration budget and does not cause a second regeneration; an abandoned transport retry consumes one transport retry from the budget of two and is only replaced within the remaining budget. This deliberately provides at-most-once *selection* behavior with explicit ambiguity and **does not claim exactly-once inference**. A call whose completion was unknown may have executed externally even if its result was never received.

Interruptions and crash boundaries are simulated with deterministic mock backends and persisted-state fixtures spanning initial calls, transport retries, regeneration, checkpoint lag, corrupt/missing artifacts and configuration mismatch.

## 11. Validation results and reproduction

Commands executed locally on 21 December 2026 with `.venv/bin/python` 3.14.4 and pytest 9.2.0:

```bash
PYTHONPATH=src .venv/bin/pytest -m "not integration" -q
# => 187 passed, 8 deselected

PYTHONPATH=src .venv/bin/pytest -m integration -q
# => 8 passed, 187 deselected
```

T03 comprises 61 focused synthetic tests: `tests/test_scorer_core.py` (10 original core tests) plus 51 added tests across `tests/test_scorer_hardening.py` (22 parametrized cases), `tests/test_backends.py` (6), `tests/test_scoring_storage.py` (4) and `tests/test_scoring_orchestration.py` (19). Coverage includes:

- numeric overflow, huge integers, non-finite floats/constants, booleans, numeric strings, out-of-range/off-grid/half-point scores and confidence values producing structured failures without crashes;
- synthetic privacy canaries for generated keys/values, essay/response/evidence text and public views; fixed sanitized failure messages and private-only diagnostics;
- auxiliary-field failures (confidence, justification, quotes, inexact evidence) leaving six-score results eligible with no regeneration, versus structural/score/truncation failures remaining regeneration-eligible;
- backend request/response compliance, immutable revision validation, effective generation-config hashing, all five outcome classifications, response validation and deterministic scripted/static mocks;
- end-to-end synthetic workflow for full/names/shuffled conditions with verified payload/config hashes, deterministic prompts, no essay ID/labels/demographics/rater fields and persisted private artifacts;
- max-two transient transport retries, bounded/injectable backoff, deterministic permanent/resource/truncation handling, separate transport/regeneration counters, at most one identical-prompt regeneration, prompt/settings identity checks and retained partial/failed attempts;
- request identity uniqueness across every input component and essay-ID exclusion from prompts;
- atomic writes/replacement failure safety, immutable no-overwrite behavior, integrity/checkpoint/attempt/manifest corruption detection, private containment/traversal/symlink rejection and public-summary privacy;
- interrupted backend calls, explicit ambiguous restart with archived marker and preserved budgets, incomplete resume, checkpoint reconciliation, completed/failed idempotency, duplicate-execution prevention and configuration mismatch rejection.

No actual model inference was performed. T01/T02 unit and local-corpus integration regression tests remain green in the same run.

## 12. Future backend integration and T04 boundary

A future real backend adapter should:

1. implement `InferenceBackend` with a stable `backend_id` and a provider/local client;
2. accept only `BackendRequest` structured messages, pinned `ModelIdentity` with immutable revision and effective `GenerationConfig`;
3. classify provider errors into `transient_failure` (timeouts/throttling/connection failures), `permanent_failure` (bad request/auth/unsupported model), `truncation` (token-limit stop with any usable partial text) and `resource_failure` (out-of-memory/exhausted local or provider resources);
4. return raw text, status, token usage when available, latency, finish reason and private metadata without embedding secrets or making retry/selection decisions itself;
5. never substitute a different model, prompt, settings or generation on retry/regeneration.

T04 and later work still include the real adapter and experiment runner/CLI, scheduling, model/resource feasibility, development pilot, final-freeze hashes/terms, held-out manifest and confirmatory analysis. `make experiment` remains a planned interface; no model/inference dependencies were installed and no GPU/API benchmark was run.

## 13. Limitations and remaining boundaries

- Only deterministic mock backends exist; no real model call, download, network/API request, GPU benchmark, pilot or held-out scoring has been executed.
- Crash recovery does not provide exactly-once inference: where an external call's completion is unknown, the orchestrator preserves an explicit ambiguous marker and refuses silent re-execution unless the caller opts into archival/restart within remaining budgets.
- The file store is designed for local single-writer scoring runs with atomic artifact replacement and integrity checks; it is not a distributed/multi-process lock coordinator or database.
- Public result-level serialization omits evidence/justification/diagnostics and execution/store public views are aggregate-only; raw/partial attempts remain in restricted private storage and must not be routed to public logs.
- Prompt/schema/rubric/config hashes remain provisional until the candidate completes the dated final-freeze amendment and resource/privacy/licensing gates.
- Evidence verification covers exact/verbatim quotes only; human-support relevance review and cross-condition duplicate-quote diagnostics remain later error-analysis work (docs/08).
- No T03 model predictions or private scoring artifacts were committed; tests write only to temporary test directories.
