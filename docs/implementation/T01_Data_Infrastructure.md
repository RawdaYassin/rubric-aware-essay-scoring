# T01 — Data Infrastructure and Dataset Processing

**Status:** T01 complete and validated on 20 December 2026 (Cairo).  
**Boundary:** This task covers only reproducible, leakage-aware data loading, audit, descriptive EDA, human-rater linkage/privacy auditing and deterministic sampling utilities. T02 has not started. No LLM inference, model scoring, pilot or power simulation was run. No held-out evaluation sample was selected or frozen. No essay text was uploaded to an external service and no Git remote was configured or pushed.

This document supplements the methodological source of truth in `docs/03_Pre_Registration.md` through `docs/11_Final_Freeze_Checklist.md`. Operational choices are recorded in `docs/Protocol_Amendments.md`; the initial preregistration configuration `config/protocol.initial.json` is unchanged.

## 1. Components and repository structure

### Implemented components

| Area | Files | Responsibility |
|---|---|---|
| Packaging and environment | `pyproject.toml`, `requirements.txt`, `requirements-dev.txt`, `requirements.lock`, `Makefile` | Pinned runtime/dev dependencies, editable package, pytest markers, validation/audit/EDA/linkage/test targets |
| Configuration | `config/data_manifest.json`, `config/audit.json`, `config/protocol.initial.json` | Verified dataset hashes/counts/columns/text hashes; audit parameters; preserved initial protocol |
| Paths/logging/serialization | `src/aes/config.py`, `src/aes/logging_utils.py`, `src/aes/serialization.py` | Project-relative paths and environment overrides; aggregate-only logging; JSON-safe conversion |
| Schema and leakage boundary | `src/aes/data/schema.py` | Canonical criteria, 9-point score grid, column groups, exact text hash, basic normalization, proficiency strata, scorer/forbidden column sets |
| Validated loader | `src/aes/data/loader.py` | Fail-closed file/SHA-256/text-content/schema/row-count/grid/split validation; separate essays, prompts, labels, metadata and scorer-safe views |
| Quality/leakage audit | `src/aes/data/quality.py` | Duplicate/overlap checks, exact/normalized duplicate detection, deterministic near-duplicate candidate scan, score/prompt/length summaries, aggregate report |
| Descriptive EDA | `src/aes/data/eda.py` | Score distributions, dev/test comparison, lengths, prompts, criterion correlations, score-level frequencies, missingness, proficiency strata, tables/figures/report |
| Linkage/privacy audit | `src/aes/data/linkage.py`, `src/aes/data/privacy.py` | Raw-rater ID linkage, text correspondence, raw-average vs final agreement, raw rating validity, flag aggregates, preliminary quarantine/review ledger, public/private output guards |
| Deterministic sampling/manifests | `src/aes/data/sampling.py` | Seed derivation, largest-remainder proportional allocation, stratified sampling without replacement, sealed manifest generation, checksum/frame/text-hash verification, privacy-safe public summary |
| CLI scripts | `scripts/run_audit.py`, `scripts/run_eda.py`, `scripts/run_linkage_audit.py` | Reproducible validation/audit/EDA/linkage entry points with aggregate-only logs and nonzero failure exits |
| Tests | `tests/conftest.py`, `tests/test_*.py`, `tests/integration/test_corpus_integration.py` | Synthetic unit tests; separate local-corpus integration tests |
| Public/private outputs | `results/audit/`, `results/eda/`, `results/linkage/`, `results/private/`, `manifests/` | Committable aggregate JSON/Markdown/PNG; Git-ignored restricted private ledgers and manifests |

### Final T01 repository structure (tracked/public files)

```text
config/
  audit.json
  data_manifest.json
  protocol.initial.json          # unchanged initial protocol
docs/
  ...                            # original protocol documents + this implementation record
  implementation/T01_Data_Infrastructure.md
scripts/
  run_audit.py
  run_eda.py
  run_linkage_audit.py
src/aes/
  __init__.py
  config.py
  logging_utils.py
  serialization.py
  data/
    __init__.py
    schema.py
    loader.py
    privacy.py
    quality.py
    eda.py
    linkage.py
    sampling.py
tests/
  conftest.py
  test_loader.py
  test_quality.py
  test_eda.py
  test_linkage.py
  test_privacy.py
  test_sampling.py
  test_scripts.py
  integration/test_corpus_integration.py
results/
  README.md
  audit/quality_audit_summary.json
  audit/audit_report.md
  eda/eda_summary.json
  eda/EDA_Report.md
  eda/tables/*.json            # 8 tables
  eda/figures/*.png            # 5 figures
  linkage/linkage_summary.json
  linkage/linkage_report.md
  private/                     # ignored; restricted ledgers (local only)
manifests/
  README.md
  private/                     # ignored; no frozen held-out manifest exists
Makefile
pyproject.toml
requirements.txt
requirements-dev.txt
requirements.lock
```

`ELLIPSE-Corpus/`, `*.csv`, `/results/private/`, `/results/raw/`, `/manifests/private/` and virtual environments are excluded by `.gitignore`.

## 2. Environment and technical decisions

### Environment

- Local validation environment: `.venv` with **Python 3.14.4** (git-ignored), `numpy==2.5.5`, `pandas==3.1.2`, `matplotlib==3.11.2`, `pytest==9.2.0`; full transitive pins in `requirements.lock`.
- `pyproject.toml` declares `requires-python >= 3.11`, editable package `rubric-aes`, and pytest marker `integration`. Default pytest selection uses `-m 'not integration'`; integration tests run separately.
- No model/inference libraries were installed. Only the standard library plus the three runtime data/plotting dependencies and pytest were added.

### Loading, validation and text preservation

- CSV files are read with `dtype=str`, `keep_default_na=False`, `na_filter=False`, UTF-8. This prevents pandas from converting IDs to numbers, coercing strings, or interpreting text values as missing. The final ID/text/metadata columns remain strings; labels and lexical columns are explicitly converted to float64 after validation; raw scores become nullable `Float64` and flags `Int64`.
- Validation fails closed on: missing file, SHA-256 mismatch, row-count mismatch, exact column set/order mismatch, manifest criteria/grid/count inconsistency, missing/duplicate essay IDs, cross-split ID overlap, wrong `set` indicator, missing required text/prompt/metadata (only `SES` is permitted to be missing, matching the documented one-cell test missingness), non-numeric lexical values, and any value outside the exact `1.0–5.0` half-point grid (`[1.0, 1.5, …, 5.0]`).
- Official splits are never merged or re-split: development 3,911; test 2,571; total 6,482.
- Exact text preservation is anchored by `text_content_sha256`: SHA-256 over the concatenation, in row order, of each text's 8-byte big-endian UTF-8 byte length followed by its UTF-8 bytes. The stored hashes are:

| File | SHA-256 | Exact text-content SHA-256 |
|---|---|---|
| `ELLIPSE_Final_github_train.csv` | `782344e99668a3ff508d7410c0eb6e36da70f3b28f81c96e367f1ca04924b06c` | `4a2f83845b6bbd5d3b47a0c8ab770baf1c1a687d209d22b1f4bb2fea0a3fda49` |
| `ELLIPSE_Final_github_test.csv` | `7e990c6392a9df9554d15bdd22f0b568d19095cd6676ad39cb1eaa69c977ed7a` | `ac73374d02dd6998df72c6fa2abd63ce9badd5681e51a40f67fd7af36a3788b1` |
| `ellipsis_raw_rater_scores_anon_all_essay.csv` | `6972b8a960fc9f1986046aacef18792438bf90326ec55a89272932453e2f519b` | `c9990cbe35aecc6b01639ac2dec233d9f112188a9c0e903ef5e30ad283b6a879` |

- `normalize_text_basic` is used only for duplicate/linkage diagnostics: Python `str.strip().lower()` followed by collapsing all whitespace runs (`\s+`) to one ASCII space. It does not correct spelling, punctuation or word order and never replaces the original stored text.
- Scorer-facing views allow only `text_id_kaggle`, `prompt`, `full_text`. The ID is bookkeeping outside the rendered prompt. Views for essays (`text_id_kaggle`, `full_text`), prompts (`text_id_kaggle`, `prompt`), labels (ID + Overall + six criteria) and metadata (demographics, lexical features, task, set) are separate. Guard functions reject forbidden scorer columns/keys; tests assert no labels, demographics, lexical features, rater fields or split indicators enter scorer payloads.

### Audit and linkage operational choices

- Near-duplicate candidates use word 5-shingles from lowercase tokens matching `[a-z0-9']+`, 64-bit `blake2b` hashes with person `aes-nd-v1`, exact Jaccard on hash sets, and prefix filtering at threshold `0.5`. The scan is deterministic (no random sampling); pairs are flagged for review only and are never deleted or relocated. Config lives in `config/audit.json`.
- Raw rater fields: zeros/out-of-grid/missing individual analytic ratings are retained for audit and counted as invalid; no imputation. Replacing raw ratings with final labels is not performed.
- Preliminary eligibility categories in `config/audit.json`:
  - Quarantine reasons (preliminary, non-exclusive): `privacy_flag_positive`, `missing_raw_link`, `duplicate_raw_identifier`, `invalid_or_missing_raw_rating`.
  - Review reasons (preliminary, non-exclusive, non-blocking provenance checks): `raw_text_not_exact`, `raw_average_disagrees_with_final_label`.
  - Quarantined records are flagged for manual review/conservative exclusion from hosted processing until resolved; review flags do not quarantine a record. These are not final sampling exclusion rules and do not assert PII or misconduct.
- No final human reliability benchmark (human-human QWK/MAE) is computed in T01. Linkage checks report raw-pair arithmetic means vs released final labels descriptively, per criterion and per split, plus a separate holistic Overall diagnostic.

### Sampling and manifest design (implemented; final sample unfrozen)

- Seed management: master seed preserved as `42` from `config/protocol.initial.json`; per-purpose/per-stratum seeds are derived as the first 8 bytes (big-endian) of `sha256("|".join([master_seed, *labels]))`; selection uses Python `random.Random` (Mersenne Twister, seed version 2) with `sample(population_sorted_by_id, k)`; version metadata is stored in each manifest.
- Strata: writing prompt × proposed proficiency stratum (`Overall` 1.0–2.5 / 3.0–3.5 / 4.0–5.0), encoded as stable JSON keys. No labels are used beyond the stratum columns chosen by the caller.
- Allocation: proportionate largest remainders with deterministic lexical tie-breaks (or caller-supplied tie-break order); IDs sorted lexicographically before selection; sampling without replacement. Sparse strata can receive zero allocation and are reported; any final sparse-cell pooling rule is intentionally deferred to the final-freeze amendment.
- Manifest schema `aes.sample_manifest.v1`: version, purpose, split, seed/RNG metadata, method, strata columns, requested/selected counts, per-stratum available/allocated counts, and private records `{order, essay_id, split, stratum, text_sha256, eligibility}`. Canonical SHA-256 (`json.dumps(sort_keys=True, separators=(",", ":"), ensure_ascii=False)`) is sealed in an `integrity` block. Verification checks schema/version, checksum, contiguous order, unique IDs, allocation sums, expected split/seed, and — when a frame is supplied — ID presence, exact text SHA-256 and stratum equality. Public manifest summaries omit record IDs, hashes and stratum keys.
- No held-out manifest was created. Unit tests use synthetic fixtures; integration testing runs a development-only dry-run manifest in a temporary directory and asserts the public `manifests/` area contains only its README and no private manifest JSON.

### Privacy and output controls

- Public outputs are aggregate JSON/Markdown/PNG only, written through `write_public_json`/`write_public_text`. `PUBLIC_FORBIDDEN_KEYS` recursively rejects restricted keys such as essay text, IDs, rater IDs, raw flag names or per-record flag fields in public JSON.
- Restricted per-record linkage/quarantine ledgers are written only via `private_output_path` under Git-ignored `results/private/audit/`; manifests belong under Git-ignored `manifests/private/`. Private ledger records contain identifiers, flags, criteria/reasons and status, never essay text.
- No raw essay text, per-ID flag or identifier appears in public audit/EDA/linkage JSON or Markdown. Logs contain counts/hashes/paths only. Privacy flags are aggregate counts only in public artifacts.
- Automated checks do not resolve privacy, licensing, hosted-service processing/retention authorization or student-level independence. No external upload occurred.

## 3. Dataset quality/leakage audit findings

Source integrity was re-verified (hashes as in Section 2); file dimensions: development **3,911 × 26**, test **2,571 × 26**, raw rater **8,890 × 21**; total final essays **6,482**.

### Duplicates, overlap, missingness, prompts and score grid

| Check | Development | Test |
|---|---:|---:|
| Duplicate essay identifiers | 0 groups | 0 groups |
| Duplicate exact essay texts | 0 groups | 0 groups |
| Duplicate lowercase/whitespace-normalized texts | 0 groups | 0 groups |
| Shared identifiers across partitions | 0 | 0 |
| Shared exact essay texts across partitions | 0 | 0 |
| Shared normalized essay texts across partitions | 0 | 0 |
| Missing values (non-zero columns) | none | 1 `SES` (0.0389%) |
| Unique writing prompts | 44 (19–297 essays/prompt) | 44 (3–192 essays/prompt) |
| Analytic criteria + Overall grid validity | all valid | all valid |

Label means (dev / test) and ranges: Overall 3.105 / 3.103 (1.0–5.0); Cohesion 3.127 / 3.124 (1.0–5.0); Syntax 3.028 / 3.030 (1.0–5.0); Vocabulary 3.236 / 3.224 (dev 1.0–5.0, test 1.5–5.0); Phraseology 3.117 / 3.122 (1.0–5.0); Grammar 3.033 / 3.024 (1.0–5.0); Conventions 3.081 / 3.077 (1.0–5.0).

### Near-duplicate scan

- Parameters: `word_shingle_prefix_filter_jaccard`, token pattern `[a-z0-9']+`, 5-word shingles, exact Jaccard threshold `0.5`, `blake2b-64` person `aes-nd-v1`, non-stochastic.
- Prefix filtering screened **145,688** candidate pairs across partitions; maximum exact Jaccard among screened candidates was **0.272727**; **0** pairs met threshold `0.5` (and 0 at 0.6, 0.7, 0.8, 0.9). Unique shingles hashed: 2,493,007.
- No candidate was deleted. This is a cross-partition near-duplicate review audit; it is **not** a pretraining-contamination or student-level independence audit.

## 4. Descriptive EDA outputs

Development data are used for methodological decisions; held-out test analysis is descriptive only for quality/integrity/sampling preparation and does not tune prompts, models, thresholds or metrics.

### Tables and figures (public, committed)

- `results/eda/eda_summary.json` and `results/eda/EDA_Report.md`.
- Eight tables under `results/eda/tables/`: `score_distributions.json`, `score_level_frequencies.json`, `dev_test_comparison.json`, `essay_lengths.json`, `prompt_frequencies.json`, `human_criterion_correlations.json`, `missingness_summary.json`, `holistic_proficiency_levels.json`.
- Five figures under `results/eda/figures/`: `score_distributions_by_split.png`, `criterion_correlation_dev_spearman.png`, `essay_length_distributions.png`, `prompt_frequencies.png`, `holistic_proficiency_levels.png`.

### Development/test label comparison (descriptive)

| Column | Dev mean | Test mean | Test − Dev | Dev SD | Test SD | TVD |
|---|---:|---:|---:|---:|---:|---:|
| Overall | 3.105 | 3.103 | −0.002 | 0.647 | 0.622 | 0.0158 |
| Cohesion | 3.127 | 3.124 | −0.003 | 0.662 | 0.647 | 0.0286 |
| Syntax | 3.028 | 3.030 | +0.002 | 0.644 | 0.635 | 0.0185 |
| Vocabulary | 3.236 | 3.224 | −0.012 | 0.583 | 0.574 | 0.0124 |
| Phraseology | 3.117 | 3.122 | +0.005 | 0.656 | 0.638 | 0.0117 |
| Grammar | 3.033 | 3.024 | −0.009 | 0.700 | 0.673 | 0.0305 |
| Conventions | 3.081 | 3.077 | −0.004 | 0.671 | 0.660 | 0.0272 |

TVD is total variation distance over the 9-level score distribution.

### Holistic proficiency levels and proposed strata

| Stratum (Overall range) | Development n (%) | Test n (%) |
|---|---:|---:|
| `low_1.0_2.5` (1.0–2.5) | 1,062 (27.15%) | 677 (26.33%) |
| `middle_3.0_3.5` (3.0–3.5) | 2,170 (55.48%) | 1,467 (57.06%) |
| `high_4.0_5.0` (4.0–5.0) | 679 (17.36%) | 427 (16.61%) |

Score-level frequencies for all nine levels of every criterion and Overall are in `results/eda/tables/score_level_frequencies.json`; for example, Overall counts in development are 9, 22, 339, 692, 1,386, 784, 553, 98, 28 across levels 1.0→5.0 (test: 2, 11, 217, 447, 949, 518, 360, 55, 12).

### Essay length (exact original characters)

| Split | Mean | SD | Min | Q05 | Median | Q95 | Max |
|---|---:|---:|---:|---:|---:|---:|---:|
| Development | 2,334.5 | 1,033.3 | 82 | 1,010 | 2,173 | 4,288 | 6,044 |
| Test | 2,296.9 | 1,028.2 | 155 | 970 | 2,151 | 4,234 | 6,024 |

`essay_lengths.json` also reports computed whitespace-word counts and the provided `num_words` column.

### Writing prompt frequencies

Both official partitions contain the same **44** prompts. Highest-frequency prompts: development — *Distance learning* 297 (7.59%), *Career commitment* 227 (5.80%), *Success and failure* 218 (5.57%); test — *Distance learning* 192 (7.47%), *Success and failure* 161 (6.26%), *Career commitment* 140 (5.45%). Smallest cells: development — *Summer projects* 19 (0.49%); test — *Seeking multiple opinions* 3 (0.12%). Full per-prompt frequencies are in `results/eda/tables/prompt_frequencies.json`.

### Human criterion correlation matrix (development, Spearman)

| | Cohesion | Syntax | Vocabulary | Phraseology | Grammar | Conventions |
|---|---:|---:|---:|---:|---:|---:|
| Cohesion | 1.000 | 0.674 | 0.642 | 0.670 | 0.621 | 0.643 |
| Syntax | 0.674 | 1.000 | 0.650 | 0.706 | 0.690 | 0.675 |
| Vocabulary | 0.642 | 0.650 | 1.000 | 0.716 | 0.634 | 0.639 |
| Phraseology | 0.670 | 0.706 | 0.716 | 1.000 | 0.706 | 0.644 |
| Grammar | 0.621 | 0.690 | 0.634 | 0.706 | 1.000 | 0.649 |
| Conventions | 0.643 | 0.675 | 0.639 | 0.644 | 0.649 | 1.000 |

Pearson matrices and Overall-vs-criterion Spearman correlations are in `results/eda/tables/human_criterion_correlations.json`.

## 5. Human-rater linkage and privacy audit findings

### Raw file and identifier linkage

- Raw rows: **8,890**; missing `text_id_kaggle`: **2,408**; non-missing IDs: **6,482**, all unique (0 duplicate identifier values/rows).
- Raw non-missing IDs not present in the final partitions: **14**; final IDs absent from raw: **14**, all in development; test missing links: **0**.
- Linked final records: development **3,897/3,911 (99.6420%)**; test **2,571/2,571 (100%)**; combined **6,468/6,482 (99.7840%)**. Rater IDs: 23 unique `Rater_1` values and 24 unique `Rater_2` values, none missing among linked records, no same-rater pairs.
- All 19 documented checks against `docs/04_Dataset_Audit_and_EDA.md` matched exactly (`documentation_crosscheck.all_checks_matched = true`).

### Text correspondence among linked records

| Split | Linked | Exact match | Normalized only | Mismatch | Exact rate | Exact+normalized rate |
|---|---:|---:|---:|---:|---:|---:|
| Development | 3,897 | 109 | 2,512 | 1,276 | 2.80% | 67.26% |
| Test | 2,571 | 78 | 1,602 | 891 | 3.03% | 65.34% |

Differences are flagged for provenance review; no explanation (formatting/revision/rating stage) is assumed.

### Individual raw-pair arithmetic mean vs released final label

Comparisons use only records where both individual ratings lie on the valid 1.0–5.0 half-point grid; this is a descriptive linkage check, not a human reliability benchmark.

| Criterion | Dev comparable | Dev equal | Dev rate | Dev max abs diff | Test comparable | Test equal | Test rate | Test max abs diff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Cohesion | 3,896 | 3,815 | 97.92% | 1.0 | 2,571 | 2,529 | 98.37% | 1.5 |
| Syntax | 3,896 | 3,832 | 98.36% | 1.0 | 2,571 | 2,522 | 98.09% | 1.0 |
| Vocabulary | 3,897 | 3,858 | 99.00% | 1.0 | 2,571 | 2,540 | 98.79% | 1.0 |
| Phraseology | 3,897 | 3,822 | 98.08% | 1.0 | 2,571 | 2,526 | 98.25% | 1.5 |
| Grammar | 3,897 | 3,813 | 97.84% | 1.0 | 2,571 | 2,525 | 98.21% | 1.0 |
| Conventions | 3,897 | 3,808 | 97.72% | 1.0 | 2,571 | 2,524 | 98.17% | 1.5 |

Agreement rates are `equal_n / comparable_valid_rows` among rows where both individual ratings are valid grid values. Test counts match the documented values in `docs/04`: Cohesion 2,529; Syntax 2,522; Vocabulary 2,540; Phraseology 2,526; Grammar 2,525; Conventions 2,524. Development equal counts: 3,815; 3,832; 3,858; 3,822; 3,813; 3,808. Full mean absolute differences and per-column counts are in `results/linkage/linkage_summary.json`.

Holistic Overall diagnostic (separately rated): development 3,869/3,893 equal (24 different, max abs diff 1.0); test 2,559/2,571 equal (12 different, max abs diff 1.0).

Row-level summaries: development rows with any analytic-criterion disagreement 362 (9.29%), complete six-criterion agreement 3,533 (90.66%), rows with any invalid/missing analytic rating **2**; test rows with any analytic disagreement 218 (8.48%), complete agreement 2,353 (91.52%), invalid/missing analytic rows **0**.

### Invalid/missing raw individual ratings and identifying-information flags

- All 8,890 raw rows: any invalid analytic rating **27** rows; missing analytic rating **0** rows. Per-column invalid counts across the 12 analytic raw columns are 18–20 (plus `Overall_1` 23, `Overall_2` 21), all zeros/out-of-grid values retained for audit.
- Linked raw rows (6,468): any invalid analytic rating **2** rows, both development; test 0. Linked per-column: `Cohesion_2` invalid 1, `Syntax_1` invalid 1; linked Overall invalid 3 (`Overall_1`) and 1 (`Overall_2`). No raw numeric cell is missing.
- Existing flag counts (aggregate only):

| Scope | Flag 1 positive | Flag 2 positive | Both | Either |
|---|---:|---:|---:|---:|
| All raw rows | 63 | 146 | 21 | 188 |
| Linked development | 29 | 66 | 10 | 85 |
| Linked test | 16 | 42 | 5 | 53 |

Flag presence is not proof that final released text contains identifying information.

### Preliminary eligibility audit (not final exclusion rules)

| Split | Final rows | Quarantined | Review required (not quarantined) | Preliminary clean | Not quarantined | Any review flag |
|---|---:|---:|---:|---:|---:|---:|
| Development | 3,911 | 101 | 3,708 | 102 | 3,810 | 3,795 |
| Test | 2,571 | 53 | 2,447 | 71 | 2,518 | 2,497 |

Quarantine reason counts (non-exclusive): development — privacy flag 85, missing raw link 14, duplicate raw ID 0, invalid/missing raw rating 2; test — privacy flag 53, all others 0. Combined quarantined = 154. Review reason counts across all final records (non-exclusive; quarantined records may also carry review flags): development raw text not exact 3,788, raw average disagrees 362; test 2,493 and 218 respectively.

The 3,708 development and 2,447 test non-quarantined records marked review-required reflect the large raw/final text and label-average discrepancies documented in `docs/04`; they are provenance review flags, not automatic exclusions. Quarantined test records (**53**) must not be sent to hosted inference unless approved privacy review resolves them; final eligibility/exclusion rules remain to be frozen.

### Privacy/leakage findings

- Public audit/EDA/linkage artifacts are aggregate-only and passed recursive forbidden-key checks and scans for essay text and IDs. No public report contains raw essay text, per-ID flags, rater IDs, or per-record linkage detail.
- Restricted local files written during T01 (ignored by Git): `results/private/audit/linkage_private_ledger.json` (6,482 per-record linkage records), `results/private/audit/preliminary_quarantine_ledger.json` (154 quarantined records), `results/private/audit/near_duplicates_private.json` (0 candidate pairs). These contain identifiers/flags/reasons but no essay text.
- No external uploads; no claims that privacy, licensing or hosted-processing authorization are resolved. Source license conflict (CC BY-NC-SA 4.0 vs CC BY 4.0) remains unresolved and requires conservative handling.

## 6. Automated tests and actual validation results

### Commands executed

```bash
make test
# PYTHONPATH=src .venv/bin/pytest -m "not integration"
# => 86 passed, 6 deselected in 14.57s

make test-integration
# PYTHONPATH=src .venv/bin/pytest -m integration
# => 6 passed, 86 deselected in 36.47s

make validate-data
# PYTHONPATH=src .venv/bin/python scripts/run_audit.py --validate-only
# => Validated development=3911 test=2571 raw=8890 (hashes, schema, grids, split)

make data-pipeline
# runs scripts/run_audit.py, scripts/run_eda.py, scripts/run_linkage_audit.py
```

### Coverage summary

- **Unit tests (synthetic fixtures, 86):** loader/schema/grid/malformed data/hash and row-count failures/missing metadata/duplicate IDs/cross-split ID overlap/text fidelity (36); quality/duplicates/overlap/near-duplicate brute-force equivalence/private-pair flagging/public privacy guard (9); EDA tables/figures/report safety (2); linkage counts/text correspondence/raw average vs final/invalid ratings/flags/quarantine/duplicate raw IDs/missing ratings/private-output containment (7); privacy guards/path containment/env config/JSON conversion/logging (7); deterministic sampling/allocation/seed derivation/stratification/sparse zero-allocation/manifest reproducibility/tamper checks/text hashes/public summary (22); CLI validation-only and synthetic pipeline scripts (3).
- **Integration tests (local ELLIPSE corpus, 6, excluded by default):** real file/text hashes and schema/counts/split integrity; real quality audit findings and public safety; real linkage/privacy audit findings and private/public separation; real EDA values and safety; development-only dry-run sampling + no frozen held-out manifest; committed public outputs safety and `.gitignore` checks.
- Integration tests are skipped automatically if `ELLIPSE-Corpus/` is absent; unit tests never require the real corpus and never assert or print real essay text.

## 7. Reproduction instructions

1. Obtain ELLIPSE and place the three required CSV files under `ELLIPSE-Corpus/` (the directory is Git-ignored). Verified filenames and SHA-256 hashes are in `config/data_manifest.json`; `load_ellipse` fails closed if any hash differs.
2. Create/activate the environment (existing `.venv` on this machine already has the pins): `make install` (creates `.venv`, installs `requirements.lock`, then editable package with `--no-deps`).
3. Validate inputs: `make validate-data`.
4. Regenerate public outputs and restricted local ledgers: `make data-pipeline` (or `make audit`, `make eda`, `make linkage`). Outputs go to `results/audit`, `results/eda`, `results/linkage` and ignored `results/private/audit`.
5. Run tests: `make test` (synthetic only) and `make test-integration` (requires local corpus); `make test-all` runs both.
6. Do not commit `.venv`, `ELLIPSE-Corpus`, `results/private`, `manifests/private`, CSV files or any private manifest. No held-out manifest is generated by these commands.

## 8. Git history, limitations and unresolved items

### Baseline history

The initial preregistration/docs commits were preserved (`f7c5d29` initial preregistration/design documentation; `6cb7c77` ignore rules/private-output exclusion). T01 work was committed in a meaningful sequence on top of them (infrastructure, loader, quality/privacy audit, EDA, linkage, sampling, tests, docs); actual commit hashes are recorded in the final task response and `git log`. Nothing was pushed.

### Limitations and unresolved items

- Privacy, licensing and hosted-service terms are unresolved; automated flags do not establish PII presence or absence. Quarantined records (154 total) require manual review; flagged test texts must be excluded from hosted inference unless approved privacy review clears them.
- Raw vs final text provenance differs for most linked records (exact matches only 109 dev / 78 test), and raw pair averages disagree with final released labels for some records; the cause/stage is unknown. A conservative linked-subset rule remains to be frozen before computing human-human QWK/MAE.
- Two linked development records have invalid zero individual ratings; 14 development final IDs and 14 raw non-missing IDs do not link; no imputation or silent reconciliation was done.
- No final human reliability benchmark (QWK/MAE) was computed in T01.
- Near-duplicate audit covers cross-partition word-5-shingle Jaccard ≥ 0.5 only; it is not a pretraining-contamination audit, paraphrase detector or student-level independence check. No candidates were found, but no candidates were deleted (flag-only design).
- Prompt/stratum cells are uneven (test prompt counts as low as 3; low/high proficiency strata ~17–27%); final sample size, sparse-cell pooling rule, exact strata binning, repeat subset and manifest freeze remain decisions for later work.
- Sampling uses Python's `random.Random` MT19937 implementation with version recorded; cross-version reproducibility relies on that recorded implementation/version and should be rechecked at freeze if the Python version changes.
- Source license conflict (CC BY-NC-SA 4.0 vs CC BY 4.0), student-level independence, and external processing/retention terms need candidate review before any hosted inference.
- No T02 rubric extraction/verification, scorer, inference, baseline, statistics or demo code exists yet; no test labels were released to any inference component. No held-out model predictions or evaluation metrics exist; test labels were read only for descriptive integrity/EDA/linkage aggregates as authorized in `docs/04`, with no test-directed tuning or sample selection.

## 9. T02 readiness

T01 provides the validated data foundation needed to begin T02 (canonical rubric JSON + arm generator) without touching held-out scoring:

- Official dev/test/raw files load with verified hashes, exact text preservation, grid/schema checks and immutable split boundaries.
- Scorer-facing input boundary is isolated and tested; label/metadata/rater leakage is rejected by guards.
- Audit/EDA/linkage/privacy outputs and private ledgers are documented, reproducible and separated by Git ignore/public guards.
- Sampling/manifest utilities are deterministic, integrity-verified and tested on synthetic and development-only fixtures; no held-out selection exists.
- Before *held-out inference* (not before T02 coding), remaining gates in `docs/11_Final_Freeze_Checklist.md` still apply: manual privacy/eligibility review and license/hosted-terms clearance, conservative human-linkage rule, development-only pilot/simulation/budget, final rubric/prompt/schema hash verification, sample size/strata/sparse-cell rule/seed/RNG/manifest freeze, and dated final amendment.
