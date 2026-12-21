# T02 — Official Rubric Extraction and Experimental Prompt Generation

**Status:** T02 implementation complete and validated on 20 December 2026 (Cairo); mandatory post-review integrity/path-containment corrections applied in commits `d675dc3` and `8c4fa1f` on 21 December 2026 (see [T03 Scorer Core](T03_Scorer_Core.md) §1).
**Boundary:** This task implements T01 data-isolation/path-containment hardening, official ELLIPSE rubric extraction/validation, deterministic generation and integrity checking of the three experimental rubric conditions, the shared response contract and a backend-independent deterministic prompt builder with synthetic tests. No LLM inference, API call, model download, response parser, scorer, pilot, simulation or held-out evaluation was run. No held-out essay was used for prompt development. No held-out sample was selected or frozen and no Git remote was pushed.

This document supplements the methodological sources of truth in `docs/03_Pre_Registration.md` through `docs/11_Final_Freeze_Checklist.md`. The initial preregistration configuration `config/protocol.initial.json` is unchanged, and the initial design documents are not rewritten. Operational choices and hash values are recorded in `docs/Protocol_Amendments.md`.

## 1. Components and repository layout

| Area | Files | Responsibility |
|---|---|---|
| Canonical JSON/hash convention | `src/aes/canonical_json.py` | Sorted compact UTF-8 JSON, exact SHA-256 helpers, JSON string-literal serialization |
| Rubric configuration | `config/rubric.json` | Non-sensitive DOCX filename, documented source SHA-256, layout/normalization metadata |
| Rubric extraction | `src/aes/rubrics/errors.py`, `canonical.py`, `extraction.py` | Stdlib DOCX table parsing, source-hash verification, canonical schema validation, layout-only whitespace normalization, source re-read verification, provenance summary |
| Condition generation/integrity | `src/aes/rubrics/conditions.py`, `integrity.py` | Preregistered mapping validation, deterministic payload generation, strict payload validation, 18 integrity checks, public-safe integrity report |
| Prompt contract/builder | `src/aes/prompts/templates.py`, `builder.py` | Exact shared system instruction, user-message template and response contract; backend-independent deterministic builder; exact untrusted-text serialization; rendered condition parity verifier |
| CLI entry points | `scripts/run_rubric_extraction.py`, `scripts/run_rubric_conditions.py` | Reproducible extraction/condition generation with fail-closed exits, private descriptor outputs and public non-sensitive summaries |
| T01 hardening | `src/aes/data/loader.py`, `src/aes/data/privacy.py` | Development-only loader never opening held-out/raw files; contained public/private output path resolution rejecting traversal and symlink escape |
| Tests | `tests/test_canonical_json.py`, `test_rubric_extraction.py`, `test_rubric_conditions.py`, `test_prompt_builder.py`, `rubric_docx.py`, extended `test_loader.py`, `test_privacy.py`, `test_scripts.py`, integration | Synthetic DOCX/conditions/prompt fixtures, error/mutation tests, CLI tests, real-corpus integration checks |
| Public outputs | `results/rubric/extraction_provenance.json`, `results/rubric/integrity_report.json` | Hashes, counts, structure, mapping and check results only; no descriptor text or other restricted content |
| Private outputs (Git-ignored) | `results/private/rubric/canonical_rubric.json`, `results/private/rubric/conditions/{full,names,shuffled}.json` | Canonical rubric with all 30 descriptors and the three descriptor-bearing condition payloads |

`/results/private/` is already ignored by `.gitignore`; `git check-ignore` confirms the canonical rubric and every condition payload remain local. `results/rubric/` contains only non-sensitive provenance/integrity metadata.

## 2. Official rubric extraction and canonical representation

### Source verification and layout

- Source file: `ELLIPSE-Corpus/ELL_Rubrics.docx`.
- Verified DOCX SHA-256: `0c0ac5dfa6ae89c9c99ffe483c13ea4a57e8152a1472797e1fe361c2c203efdc`, matching the hash documented in `docs/04_Dataset_Audit_and_EDA.md` and recorded in `config/rubric.json`.
- Parsing uses only the Python standard library (`zipfile` + `xml.etree.ElementTree`) on `word/document.xml`, avoiding new dependencies.
- Structural verification requires exactly one table with 7 rows × 8 columns: merged group-header row containing `HOLISTIC` and `ANALYTIC`; criteria header row `""`, `Overall`, then the six canonical criteria in canonical order; five score rows ordered `5, 4, 3, 2, 1`.
- Extraction reads only the 30 analytic descriptor cells (6 criteria × 5 score levels). The five `Overall` holistic cells, the holistic/analytic group header, the title and all non-table paragraphs (14 paragraphs, including the supplementary key-terms/glossary material) are excluded.
- Missing, duplicate, unexpected or reordered criteria; missing/duplicate/invalid/out-of-order score-level labels; missing descriptor cells; multiple/missing tables; invalid DOCX containers; and source-hash mismatches all fail closed.
- After extraction, the source DOCX is read again and all 30 canonical descriptors are re-verified cell by cell. Validation returned `30/30` extracted and `30/30` verified.

### Normalization and preservation

Only layout whitespace inside each descriptor cell is normalized:

1. Cell paragraphs in document order are joined with a single ASCII space.
2. Runs of whitespace are collapsed to one ASCII space and leading/trailing whitespace is stripped.
3. `content_edits` is `none`: wording, punctuation, capitalization, embedded criterion terms and existing source typos/irregular spacing patterns are preserved; nothing is invented, corrected, reworded or truncated.

This policy is encoded in `NORMALIZATION` and `config/rubric.json`; the validated canonical JSON records the same policy.

### Canonical rubric schema

```json
{
  "schema_version": "aes.canonical_rubric.v1",
  "source": {"filename": "ELL_Rubrics.docx", "sha256": "<verified DOCX SHA-256>"},
  "criteria_order": ["Cohesion", "Syntax", "Vocabulary", "Phraseology", "Grammar", "Conventions"],
  "score_levels": ["1", "2", "3", "4", "5"],
  "allowed_scores": [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0],
  "descriptors": {"<criterion>": {"1": "<normalized cell>", "2": "<...>", "3": "<...>", "4": "<...>", "5": "<...>"}},
  "normalization": {"scope": "descriptor_cell_text_only", "paragraph_join": "single_ascii_space", "whitespace": "collapse_whitespace_runs_to_single_ascii_space_and_strip_ends", "content_edits": "none", "notes": "..."}
}
```

`validate_canonical_rubric` rejects extra/missing top-level keys, wrong schema version, invalid source hash format, wrong criteria order, wrong score levels/grid, changed normalization policy, missing/extra criteria (including `Overall`), missing/extra levels, blank/non-string descriptors, unnormalized descriptor text and any count other than 30. The canonical JSON is stored canonically (sorted keys, compact separators, UTF-8, no trailing newline) in Git-ignored `results/private/rubric/canonical_rubric.json`.

- **Canonical rubric JSON SHA-256:** `889e17b7d8710d4b96f82169c719ef87bf7a12108656d780dafc9cd6c9cd977b`
- **Public extraction provenance:** `results/rubric/extraction_provenance.json` records source hash match, layout/counts, normalization policy, criteria/levels/grid and canonical hash; it contains no descriptor text.

No manual content edits were applied to the DOCX text. Candidate visual review of the licensed source against the private canonical JSON remains appropriate before final freeze; the committed public artifacts are non-sensitive and sufficient for reproducibility checks.

## 3. Deterministic rubric conditions and integrity controls

### Preregistered mapping

The mapping is read from `config/protocol.initial.json` (`shuffle_mapping_display_to_source`) and never regenerated or selected at runtime:

| Displayed criterion | Descriptor block source |
|---|---|
| Cohesion | Vocabulary |
| Syntax | Cohesion |
| Vocabulary | Phraseology |
| Phraseology | Conventions |
| Grammar | Syntax |
| Conventions | Grammar |

Validation fails closed if the mapping is missing, not a bijection over the six criteria, contains an invalid source, or leaves any fixed point. `config/protocol.initial.json` remains unchanged (`c0c62469c6a08d66d190cf386809add8cb3848260b685ed85951709ff60ecdfa`).

### Generated payloads

All payloads share `schema_version: "aes.rubric_condition_payload.v1"`, the same 9-point `score_grid`, and the same six criterion names/order. No payload contains a condition label, source-block label, mapping, essay/sample ID, model/backend field or hidden metadata.

- **Full:** six entries `{"name": criterion, "descriptors": {"1": ..., ..., "5": ...}}` using that criterion's own five-level block (30 descriptors).
- **Names:** six entries `{"name": criterion}` only; zero descriptors/definitions; the common system instruction and score grid remain unchanged.
- **Shuffled:** six entries with the same displayed names/order and mapped whole five-level blocks (30 descriptors); every level association, wording, punctuation and embedded criterion term comes verbatim from the mapped source block. No level is shuffled and no criterion keeps its own block.

Descriptor-bearing payloads are stored only in Git-ignored `results/private/rubric/conditions/`:

| Condition | Descriptor count | Canonical payload SHA-256 |
|---|---:|---|
| `full` | 30 | `9d5344bebdbd6a0caf3ed53a6a3e0f7e01680b885b554911d1b5f8eec432f2d1` |
| `names` | 0 | `55099b61ce9ad0236022e84d00e5efd0d661f02c3b9b79eff75c1af0602f46e8` |
| `shuffled` | 30 | `021a3241bcaba8c02cf0ec345c0b7285408cf6acd6fac29a6b548a5456ee26d9` |

### Integrity checks

`verify_condition_integrity` raises on any failure and returns 18 passing boolean checks:

- all conditions have the same six names/canonical order and identical score grid;
- full descriptor count 30, shuffled descriptor count 30, names descriptor count 0 with entry keys exactly `{"name"}`;
- full and shuffled have identical `(level, descriptor-text)` and descriptor-text inventories;
- full matches canonical descriptors; shuffled matches the exact mapped canonical source blocks, mapping is a bijection with no fixed point and matches the preregistered protocol, and no displayed criterion retains its own block;
- no holistic `Overall` criterion or top-level overall field exists;
- deterministic regeneration/repeated generation and canonical hashes agree; submitted payloads equal deterministic regeneration.

`results/rubric/integrity_report.json` is public-safe: it records source/canonical hashes, descriptor counts, condition structures and payload hashes, the public mapping (already in `docs/06` and `docs/05`), all check results, and the template/contract hashes below. It contains no descriptor text. Its `tokenization.status` is `not_assessed`: no token-count parity is claimed, because actual token counts depend on the model tokenizer and must be measured/evaluated at T04.

## 4. Shared response contract and deterministic prompt builder

### Frozen initial templates

`src/aes/prompts/templates.py` reproduces the exact initial wording from `docs/06_Scorer_Technical_Specification.md`; tests compare the constants directly with the Markdown source. The system instruction and user template are identical across conditions, models, essays and backends; only the canonical rubric payload slot differs. No few-shot example, gold label, sibling condition text, essays/IDs/metadata, model-specific text, truncation or chain-of-thought request is present.

- **System instruction SHA-256:** `eb0f5776671bfdb6ffa83d463519c6034d9181fb843ef783ee590833a62461bc`
- **User-message template SHA-256:** `cccd60ccf5b109d3d4431f74f5de4d33ec908635865f8ae9a01ea1272a23e791`
- **Shared response-contract SHA-256:** `3317d5e3e4d4f2980dfee55cf0f4b4fe951b38b0d58ce9460a0dde29df46b6ff`

Hashes of literal instruction/template strings use the exact UTF-8 text bytes (no added newline/normalization); the structured response contract uses the canonical JSON convention.

### Response contract (design only)

The shared contract specifies one top-level JSON object with only `criteria`, exactly the six criterion keys, no holistic score/extra keys and per-criterion numeric `score` on the fixed grid (no coercion/rounding/clamping), numeric finite `confidence` in `[0,1]` (self-reported, not calibrated), nonempty concise criterion-specific `justification` and 1–2 nonempty short verbatim `quotes` matching the decoded essay exactly. **No response parser or evidence validator is implemented in T02**; that remains T03.

### Builder behavior

`build_prompt(essay_text=..., writing_prompt=..., condition=..., rubric_payload=...)` is keyword-only, backend-independent and returns immutable `BuiltPrompt`/`PromptMessage` records plus serialized fields and hashes. It accepts no essay ID, label, demographics, split indicator, rater field, lexical features, model/backend option or condition/mapping metadata. It:

1. validates condition and payload structure (rejecting hidden metadata/condition/mapping fields and malformed descriptors/levels) and verifies the payload SHA-256 is bound to the requested experimental condition (post-review correction `d675dc3`), rejecting full/shuffled substitution and modified descriptor blocks;
2. serializes the payload as canonical compact JSON and verifies exact JSON round-trip;
3. serializes the writing prompt and essay as JSON string literals with `ensure_ascii=False`, preserving every character including quotes, backslashes, newlines, CRLF, tabs, leading/trailing whitespace, Unicode/emoji and instruction-like text; verifies exact decoded round-trip and that the serialized literals appear in the rendered user message;
4. inserts them into the common template and verifies the result; no truncation or text cleaning occurs.

`verify_prompt_condition_parity` mechanically verifies that rendered system messages, template/contract hashes and user-message text outside the rubric payload are identical across all three conditions; any drift (e.g., different essay text or system text) fails. Synthetic examples show the same template prefix/suffix and essay literal in all conditions, with only the rubric JSON payload changing:

- `full`: six criterion names with aligned descriptor blocks;
- `names`: six criterion names only;
- `shuffled`: six criterion names with mapped whole blocks (no source/mapping keys).

The builder itself does not render or persist essays; future T03/T04 runners will pass one essay at a time and must not log essay text.

## 5. T01 hardening (data isolation and output containment)

- `load_development_only(...)` returns a `DevelopmentDataset` exposing development-only views (`essays`, `prompts`, `labels`, `metadata`, `scorer_inputs`, `scorer_records`). It loads/validates only the development split file and never opens or hash-checks the held-out test CSV or raw-rater CSV. `source_paths` contains only `"development"`, and the object has no `test`/`raw` attributes. Existing `load_ellipse(...)` behavior is unchanged for T01 descriptive operations.
- `private_output_path` now rejects empty, absolute and `..` components, resolves the complete target (not only its parent), requires strict containment under `results/private/`, and rejects protected-root symlinks, directory symlinks and leaf symlinks escaping the root.
- `public_output_path` now requires strict containment under `results/`, rejects absolute/traversal/empty components and `private`/`raw` segments, validates resolved path components, and rejects paths resolving into the private or raw output directories, including direct and indirect symbolic-link chains (post-review correction `8c4fa1f`).
- Regression tests use synthetic corpora with deleted test/raw inputs, hash-call tracking, traversal/absolute components and directory/leaf/root symlink escapes.

## 6. Tests and actual validation results

Commands executed locally on 20 December 2026:

```bash
make test
# PYTHONPATH=src .venv/bin/pytest -m "not integration"
# => 123 passed, 8 deselected

make test-integration
# PYTHONPATH=src .venv/bin/pytest -m integration
# => 8 passed

make rubric
# runs scripts/run_rubric_extraction.py then scripts/run_rubric_conditions.py
# => 30/30 descriptor cells extracted and verified; all integrity checks passed
```

Synthetic unit coverage (`tests/`, 123 passing):

- **Canonical JSON (4):** sorted/compact UTF-8 serialization, no trailing newline, non-finite rejection, exact SHA-256, insertion-order invariance, literal round-trip/type errors.
- **Rubric extraction (10):** synthetic DOCX structural extraction, exclusion of `Overall`/glossary/title, deterministic hashes, provenance without descriptor text, whitespace-only normalization preserving typos/punctuation/Unicode, hash/container/table/group/Overall failures, missing/duplicate/unexpected/reordered criteria, missing/invalid/duplicate levels, canonical mutation rejection, source re-read tamper detection, config/document hash consistency.
- **Conditions/integrity (6):** exact preregistered mapping and derangement, condition contents/counts/names/grid, whole-block/level association preservation, determinism and canonical hash stability, public-safe report/no descriptor text, payload/mutation/count/metadata rejection, mapping validation.
- **Prompt builder/contract (11):** exact prompt-template match to docs/06, frozen hashes/placeholders, response-contract fields, no ID/label signature, rendered condition parity (only payload differs), exact untrusted text/Unicode/newlines/quotes/instruction-like text preservation, determinism/immutability/no condition/mapping metadata, invalid input/payload rejection, parity drift detection.
- **T01 hardening (3 additional):** development-only loader isolation/hash tracking, traversal/absolute/symlink path containment.
- **CLI end-to-end (3 additional):** synthetic extraction→conditions pipeline, fail-closed hash mismatch, missing canonical rubric failure.
- **Existing T01 tests:** loader/schema/grid/privacy/quality/EDA/linkage/sampling suites remain passing.

Integration coverage (`tests/integration/`, 8 passing against local ELLIPSE corpus): existing T01 real-hash/data-findings/privacy/sampling checks plus development-only real split isolation, official DOCX extraction (30/30 cells, source hash, canonical hash), committed public provenance/integrity equality, exact mapping and payload hashes, public output safety and ignored-private rules.

## 7. Reproduction instructions

1. Keep the licensed local `ELLIPSE-Corpus/ELL_Rubrics.docx` in place (the corpus directory is Git-ignored). Verify `config/protocol.initial.json` and `config/rubric.json` are unchanged.
2. Run `make rubric` (or `make rubric-extract` then `make rubric-conditions`) with the local `.venv`.
3. Inspect public non-sensitive outputs under `results/rubric/`; restricted descriptor artifacts are written under Git-ignored `results/private/rubric/`. Do not add private artifacts to Git or redistribute descriptor text.
4. Run `make test` (synthetic/unit, no real corpus required), `make test-integration` (local corpus), or `make test-all`.
5. Do not run `make experiment`, model adapters, APIs or held-out inference; those interfaces remain unimplemented/planned.

## 8. Git history, limitations and unresolved items

- Baseline before T02: `e4df661` (T01 docs), preserving initial preregistration `f7c5d29` and later T01 history. T02 work was committed in logical sequence: `f6d5f73` T01 isolation/path hardening; `b9f0db0` rubric extraction; `0a62738` condition generation; `4a15650` prompt builder/contract; `6fd15a1` synthetic/integration tests; documentation commit follows in `git log`. Nothing was pushed.
- **Licensing/distribution unresolved:** `ELL_Rubrics.docx` and descriptor-bearing output remain restricted local artifacts; only hashes/counts/structure/mapping/normalization/check metadata are committed. Public reports contain no descriptor text. Challenge/source license conflict still requires candidate resolution before any redistribution or hosted processing.
- **Prompt freeze still pending:** templates reproduce `docs/06` initial draft wording exactly and remain provisional; final prompt/template/schema hashes and token/context policy are freeze-checklist items pending development-only feasibility (no test outcomes used). T02 did not optimize prompts or alter research questions/hypotheses/mapping.
- **No token parity claim:** context lengths differ across conditions; tokenization/token-count checks and max context policy are deferred to T04. No truncation is applied anywhere in T02.
- **No output parser/validator:** T03 remains responsible for deterministic response parsing, score-grid/confidence/justification validation, exact quote-evidence validation, failure classification/recovery and score availability rules. T02 only freezes the contract and templates.
- **Extraction parser scope:** stdlib parser targets the documented single main `word/document.xml` table; malformed/nonconforming layouts fail closed. Source re-verification uses the same structural parser. Public provenance records normalized layout counts; any future DOCX change is rejected via SHA-256. Candidate visual review of all 30 cells against the private canonical JSON before final freeze is recommended.
- **Shuffled condition semantics:** mapped blocks preserve embedded source criterion words and may contradict the displayed criterion label; this is the intended negative control, not a defect, and no source/mapping metadata is exposed to the model.
- **No inference/model work:** no LLM calls, external uploads, downloads, model dependencies or held-out scoring; no held-out essay IDs or texts were used for prompt/condition development; no frozen held-out manifest exists.

## 9. T03 readiness

T02 leaves T03 a stable, validated interface without leaking restricted data:

- Deterministic generated conditions and validated canonical JSON can be loaded privately by T03/T04; payload validators reject hidden/extra metadata and malformed levels/criteria.
- Exact templates, common response contract and stable hashes are available; the parity verifier verifies rendered prompt differences are confined to the payload.
- The builder accepts only essay text, writing prompt, condition and validated rubric payload; untrusted strings are round-trip verified as JSON literals and no IDs/labels/metadata are accepted.
- Development-only loading protects held-out inference access; output path containment prevents public/private path escapes.
- Remaining before held-out inference (not T03 coding blockers): candidate review of final prompt/schema/rubric hashes; privacy/license/hosted-terms gates; development-only pilot/feasibility and token/context measurement; manual eligibility/exclusion and human-linkage rule; final sample/manifest/config freeze and dated amendment; T03 response parser/validator and T04 inference runner/checkpointing then remain.
