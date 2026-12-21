# T03 — Deterministic Scorer Core and Result Schema

**Status:** T03 implementation complete and validated on 21 December 2026 (Cairo), following the two mandatory T02 regression corrections.  
**Boundary:** This task implements scoring configuration identity, expected/actual condition-payload hash verification before scoring, deterministic response extraction/parsing, six-criterion score/format/evidence validation, result schema and at-most-one-attempt selection policy. No model inference, adapter, API call, download, pilot, simulation, response generation or held-out evaluation was run. No held-out essay or test label was used for development. Prompt wording, canonical rubric content, preregistered mapping and `config/protocol.initial.json` are unchanged.

This document supplements the methodological sources of truth in `docs/03`–`docs/11`. Operational choices are recorded in `docs/Protocol_Amendments.md`.

## 1. Mandatory T02 regression corrections

Two independent findings were fixed in separate commits before T03:

1. **`d675dc3` — `fix: enforce experimental condition payload integrity`**
   - `src/aes/rubrics/conditions.py` now binds conditions to verified canonical payload SHA-256 hashes, validates the canonical rubric and preregistered shuffle mapping, and verifies deterministic regeneration plus expected-versus-actual payload hashes.
   - Official public bindings remain the T02 values: canonical rubric `889e17b7...cd977b`; full `9d5344be...32f2d1`; names `55099b61...02f46e8`; shuffled `021a3241...e26d9`. No rubric text, mapping or prompt wording changed.
   - `build_prompt` fails closed when a structurally valid payload is bound to the wrong condition (e.g. shuffled substituted as full) or when any descriptor block is modified.
   - Regression tests cover full/shuffled substitution, names/full substitution, modified full/shuffled descriptors, canonical-hash mismatch, expected-hash mismatch and substituted-payload rejection.
2. **`8c4fa1f` — `fix: prevent public output access to restricted directories`**
   - `public_output_path` now validates resolved path components and rejects targets inside both `results/raw/` and `results/private/`, including direct and indirect symbolic-link chains and links to nested restricted subdirectories.
   - Regression tests cover a symlink pointing to `results/raw/`, an indirect symlink chain into `results/raw/`, an indirect chain into `results/private/`, a nested restricted symlink and normal public resolution.

Both fixes were verified against all existing T01/T02 unit and local-corpus integration tests before T03 work began.

## 2. T03 components and repository layout

| Area | Files | Responsibility |
|---|---|---|
| Configuration identity | `src/aes/scoring/config.py` | `ScoringConfiguration`, canonical rubric/condition/mapping/prompt/response-contract bindings, configuration SHA-256, expected/actual validation |
| Parser/validator | `src/aes/scoring/parser.py` | Deterministic single-JSON-object extraction, optional one-fence removal, strict schema/score/confidence/justification/quote validation, exact vs normalized quote diagnostics |
| Result schema/failures | `src/aes/scoring/result.py` | Frozen result/failure/quote records, separate score/format/evidence flags, failure categories and retry classification, privacy-safe public serialization |
| Core/recovery policy | `src/aes/scoring/core.py` | Pre-scoring configuration and payload-hash check, retry eligibility, first-eligible attempt selection retaining all attempt diagnostics |
| Package exports | `src/aes/scoring/__init__.py` | Public scoring API |
| Tests | `tests/test_scorer_core.py` | Synthetic valid/invalid grid, missing fields, malformed JSON/fences, hallucinated/transformed quotes, Unicode/newlines, substitution/tampering, configuration identity and recovery tests |

No script or model adapter was added; `make experiment` remains a planned T04 interface.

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

`score_response` calls `validate_scoring_configuration` and `configuration.verify_payload(condition, rubric_payload)` before parsing any response text. Wrong-condition substitution, modified descriptor blocks, malformed/tampered configuration identity or expected/actual hash mismatch raise `RubricValidationError`.

## 4. Deterministic response parsing and validation

`evaluate_response` / `score_response` never repair, coerce, round or clamp model output:

- Accepts one JSON object as the whole response (surrounding whitespace allowed) or wrapped in one Markdown code fence (`json` or plain). Prose, multiple JSON values, malformed fences, duplicate keys and non-finite constants fail with parse failures.
- Top-level object must contain only `criteria`; `Overall` or other extra top-level keys fail schema validation. `criteria` must be an object with the six canonical criterion keys; extra criteria fail and missing criteria are unavailable.
- Per criterion, required keys are exactly `score`, `confidence`, `justification`, `quotes`; extra keys fail schema. Missing fields receive field-specific failures.
- Scores must be finite JSON numbers exactly on the 1.0–5.0 half-point grid. Strings, booleans, off-grid values, rounding and clamping are rejected. A missing/invalid score is unavailable and never imputed.
- Confidence must be a finite JSON number in `[0, 1]`; justification must be a nonempty string (the 20–40 word guidance is not a hard rejection). These are recorded as confidence/justification failures separate from score availability.
- Quotes must be an array of 1–2 nonempty strings. Each quote is checked by exact substring against the original decoded essay; whitespace/case-normalized matching is recorded as a diagnostic only. Exact match is required for evidence validity. Failure messages never include quote or essay text.
- Valid numeric scores are retained when only quote/evidence or format fields fail, with separate flags: `score_available`, `confidence_valid`, `justification_valid`, `quotes_valid`, `format_valid`, `evidence_valid`, `fully_valid`.

Failure categories are `parse`, `schema`, `score`, `confidence_justification`, `quote`, `transport` and `truncation` (the last two defined for future adapter use). Result records expose all failures per top-level/criterion, counts and `to_public_dict()` without justification or quote text.

## 5. Retry and attempt selection policy

- `should_retry_attempt` permits at most one identical-prompt regeneration (default maximum two attempts) only for parse/schema/score/confidence/justification failures.
- Evidence-only failures (missing/invalid/non-exact quotes) never trigger retry or score correction; the valid score remains available.
- `select_first_eligible_attempt` selects the first eligible output, marks recovery when attempt 2 is selected, retains both attempts and diagnostics, enforces same condition/configuration/payload hashes and contiguous attempt numbers, and exhausts without fabricating scores when no attempt is eligible.
- Backend transport, raw response persistence, checkpoint/resume, actual regeneration calls and scheduling remain T04.

## 6. Validation results and reproduction

Commands executed locally on 21 December 2026:

```bash
make test
# PYTHONPATH=src .venv/bin/pytest -m "not integration"
# => 136 passed, 8 deselected

make test-integration
# PYTHONPATH=src .venv/bin/pytest -m integration
# => 8 passed
```

`tests/test_scorer_core.py` adds 10 synthetic tests covering: valid complete output and privacy-safe public serialization; configuration identity hashes and drift/mismatch detection; wrong-condition payload substitution, descriptor tampering, wrong mapping and expected-hash failure before scoring; invalid grid/no-coercion including int acceptance; missing criterion/score/confidence/justification; quote evidence failures retaining scores and never retrying; Unicode/newline exact vs normalized quote matching; malformed JSON/fences/schema/duplicate keys; retry/selection retention and exhaustion; and direct parser invocation. No actual model inference was performed.

## 7. Remaining boundaries

- No inference adapter, model download, API call, checkpoint/resume runner, real-response collection, development pilot, synthetic timing benchmark or held-out scoring exists yet (T04 onward).
- Prompt/schema/rubric hashes remain provisional until the candidate completes the dated final-freeze amendment and resource/privacy/licensing gates.
- Human-support relevance review and cross-condition duplicate-quote diagnostics remain error-analysis work (docs/08); T03 verifies exact/verbatim evidence only.
- `results/` contains no T03 model predictions because none were generated.
