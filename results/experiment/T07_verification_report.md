# T07 verification report

**Scope:** sealed held-out test split, predesignated 300-essay Kaggle operational fallback (`kaggle_fallback_300`).

**Operational fallback reason:** Colab GPU quota exhaustion and inability to start a second Kaggle GPU session.

**Verification date:** 22 December 2026 (Cairo), Python 3.14.4 in the repository `.venv`.

This report records input binding, reproduction, test, privacy and commit verification for the T07 final statistical analysis and reporting set. It contains only aggregate counts, public hashes and environment facts; no essay text, identifiers, record keys, request IDs, gold vectors, raw responses, quotes, justifications, human-rater rows or private paths are included beyond documented local-only locations. The registered confirmatory analysis was not modified and no inference was rerun.

## 1. Input binding and integrity

All private inputs remain Git-ignored under `results/private/`; `git ls-files results/private` returns zero tracked files.

| Input | Binding / SHA-256 |
| --- | --- |
| Frozen packet file (`scorer_packet.json`) | `ebcd0034b1bf85fc09a54c8105f625c3907f72b171fb06d249c544104cce7a32` |
| Frozen packet canonical `packet_sha256` | `18cdaf15c8b01592318a200791e77b65f46303af481d706620bf893f6dce510a` |
| Frozen manifest canonical `manifest_sha256` | `d3fe7d22248db61c1feed46ba191147dbd3b7c334e474c845b5da0faa5f1e010` |
| Frozen configuration canonical `configuration_sha256` | `ac912075f187071799cab35ebf8856ee6ec2b3b0217d1dc2ec3cb390a96f8a59` |
| Distributed configuration file (`config/main_evaluation.distributed.json`) | `775f73a93ea109bac6d048d8ba813db5b8dd98eeebab62d07573f006f6000548` |
| Sealed gold file (`gold_LOCAL_ONLY.json`) | `135e0d54889d6247502224a956dd03c46f458dd5f2307e76c9118f03a5b335c9` |
| Sealed gold canonical `gold_sha256` | `738e3c19ed5832fba69b348461de324345a0e326e7c8ef8965e3cb91ac323d05` |
| Sealed private predictions (`PRIVATE_predictions_300.json`) | `7909451f792ae9b3b18747ba8c83cb51fa73690765b79f9faebec6e2e97164f5` |
| Private verified human reference (`human_reference_PRIVATE.json`) | `b8c1ac18a8f638c5f034e663b96df24cc2b8d5f47746362c1adabe5bd644fb21` |
| Preserved worker bundle (`PRIVATE_kaggle_worker_bundle.zip`) | `56865474bcc404348d5788eda4a4fabf261883ccfebe4de96cd0dd6921c16c4a` |
| Unchanged registered analysis implementation (`src/aes/experiment/analysis.py`) | `ace437f662594c0708e8a51de9e8e0207cee505ec920434754d28200eb9acf6d` |
| Additive extended analysis script (`scripts/t07_extended_analysis.py`) | `e35d317236d236ccf16f9700d30c72be8b8c1e5b781a155dfc1927bc2419bff4` |
| New helper/privacy/human-validation tests (`tests/test_t07_extended_analysis.py`) | `39640dde442953ddc1b69d6778ef19f0d273e82402316e5387e352bc5c582ba4` |

Packet verification, packet/gold/manifest/configuration bindings, prediction/gold canonical digests, fallback key coverage (300), repeat key subset (50) and human-reference linkage checks (packet SHA match, `verified_linkage: true`, unique keys, frozen score grid, rater average equals sealed gold) all passed. The human reference contains 14 verified-linked rows across the frozen 500-essay packet, of which 9 fall in the analyzed 300-essay fallback; the remaining 5 are in the unexecuted Colab 200-essay complement.

## 2. Public output hashes

Registered confirmatory output and consolidation report:

| Artifact | SHA-256 |
| --- | --- |
| `results/experiment/final_analysis.json` | `487057d9800a85c8f0babb24f86144891f6cd8f1a881da6ff5d4277446581742` |
| `results/experiment/main_execution_report.json` | `91bcebc08067c45a9aeec5a5bf283a8ab86feceadbe0f3d871311494521a23c4` |
| `results/experiment/final_error_analysis.json` | `e34c81ed70382630656663267266730e4118411b91f793898f26a5d24ee3d118` |

Generated tables (11):

| Table | SHA-256 |
| --- | --- |
| `t07_baseline_comparison.md` | `e52ec79e6055ed77b8ded0224bfe10f25a8be2a131ca62345ae1e5b3bb05e33c` |
| `t07_condition_metrics.md` | `f6278797406b72ac09f0e3026129dfa7410412b070524ca52ebf31d48032da6c` |
| `t07_confidence_analysis.md` | `9e7b5555d8126e71efd71ae8d654dd798c4922bc083eab3b48bbea8d940023e4` |
| `t07_error_by_criterion.md` | `3f009e9ca259af448f9f9acbb4647da0f45879e72bc7fd9736fff7dc0e762718` |
| `t07_error_by_essay.md` | `8e7e91c9e787242c242a12f0e9019632f95c9a8719cbbc43016fee033c418e5b` |
| `t07_error_by_score_level.md` | `45c46625bdb2e604e0e1dbe80492ffb4f665c2fa0343b689e32ff1ef5412af43` |
| `t07_exact_quote_validation.md` | `446ebfbec78579dcc9d8cdd450c72c7245873b969c3e568871a4579d6f667e72` |
| `t07_execution_summary.md` | `704736b592a2419a2ba2fd12c7976969b28fdedc3ae905e8df6acca0225f0dfd` |
| `t07_human_reliability.md` | `9751b86ac2504501e5cc7ca32c8e21dd0028890da25a0180b90ea7500d09e22f` |
| `t07_primary_contrasts.md` | `71251fe5187b79e69d29d027ae0ad1c58bd41059ddc959477ae189e03e0e5a39` |
| `t07_repeat_consistency.md` | `f8b780a22582c9bd8e8968398538c932ff149cd4ff9821d17cb80f8080412069` |

Generated figures (7):

| Figure | SHA-256 |
| --- | --- |
| `t07_condition_metrics.png` | `4942a19fc6fecb13628b1790de3055a63880c720b342943945bcf6164f4b1f75` |
| `t07_confidence_and_evidence.png` | `f64286a2461eeee53bc022a7e944e35d42696c61f80d080f3016b02a45bdc6d1` |
| `t07_confusion_matrices.png` | `8ca3507307b106461eb2d5dfaafd24c683ac98c8626e422e4077880ca4e9fb88` |
| `t07_error_level_and_magnitude.png` | `30c1cac8e4be67f49ff900470bd5e24f99b9d5df54350636a205c9c36eb76380` |
| `t07_essay_error_distribution.png` | `9705511678b4ecbab282271d054dcd271c94ee2d4976b7bf27b72cc93517295a` |
| `t07_primary_contrasts.png` | `176f5585053e96c587d92b3ddfb1ae11c671031f8084599d73249800d6ce82a0` |
| `t07_repeat_consistency.png` | `252109c157841bf40a86d7696d313ee9056c44ff1cd9e2f24e3bd1f26d111983` |

Combined order-sensitive SHA-256 over the 21 machine-generated public experiment artifacts listed above (3 JSON + 11 tables + 7 figures): `d6544fb345970e3d9254b0aa75e29d74e3927f129c9e1d806784239fec1a682a`. Combined digest over the 19 extended outputs (JSON + 11 tables + 7 figures): `8c653d38f05cbe4b7474d565f228b5b8741300e9f7f20ffc4505806c4839c2de`.

## 3. Deterministic reproduction

- The unchanged registered analysis command was rerun on 22 December 2026 to a temporary output path; its SHA-256 was `487057d9800a85c8f0babb24f86144891f6cd8f1a881da6ff5d4277446581742`, byte-identical to `results/experiment/final_analysis.json`. Earlier bundle import/consolidation had likewise reproduced `main_execution_report.json` (`91bcebc0...`) byte-identically against the frozen packet and private bundle without rerunning inference.
- After the final script edit (`f3097af98c52fc7350668596f46964a5ea5633b7`), `scripts/t07_extended_analysis.py` was rerun on 22 December 2026 with the sealed packet/gold, consolidated predictions, registered `final_analysis.json`, execution report and verified human reference. All 19 extended public outputs (JSON, 11 tables and 7 figures) reproduced byte-identically; hashes matched the table above and `git status` remained clean for all tracked artifacts.
- Full reproduction commands and paths are recorded in `docs/implementation/T07_Final_Statistical_Analysis.md` §5. No inference was rerun, no model weights were downloaded, and no frozen prompt/rubric/scorer/analysis code was changed.

## 4. Test verification

- `PYTHONPATH=src .venv/bin/pytest -m "not integration" -q` on 22 December 2026: **253 passed, 8 deselected** (24.90 s).
- `PYTHONPATH=src .venv/bin/pytest tests/test_t07_extended_analysis.py -q`: **30 passed** (0.60 s). These synthetic tests cover Spearman helpers, bootstrap CI handling, formatting/Markdown escaping, distribution summaries, score-matrix validation, deterministic paired bootstrap direction/seed behavior, public payload forbidden-key guards, private-identifier substring guards, and human-reference binding/shape/grid/duplicate/unknown-key/average validation.
- The 8 local-corpus integration tests were not rerun to avoid opening held-out corpus text; they are unchanged from their previously documented **8 passed** result, and no integration-covered code was modified.

## 5. Privacy and leakage scan

Final scan scope: **205 public tracked or non-ignored untracked files** in the repository, including this report, all T07 Markdown reports, all 11 tables, both public JSON analysis outputs, the execution report, all figures and tests (private `results/private/`, `.git`, `.venv` and the local corpus are excluded from the public scan set).

- **Identifier scan:** 2,200 unique private identifiers (500 record keys, 500 essay IDs and 1,200 request IDs; 14 human-reference record keys are a subset of the 500 record keys) matched against every public file: **0 hits**.
- **Essay-text scan:** 1,060,511 unique normalized 64-character windows from all 500 private packet essays matched against normalized public file contents: **0 hits**. No essay text or verbatim quotes are published.
- **JSON structure/privacy:** no `NaN`/`Infinity` tokens in public JSON; no forbidden per-record/private keys (`record_key`, `request_id`, `essay_id`, `essay_text`, `writing_prompt`, raw response/quote/justification/rater fields or score vectors) in the three public experiment JSON files; the T07 public-payload guard passed on `final_error_analysis.json`.
- **Figure metadata:** all 12 public PNG files (including the 7 T07 figures) were parsed for `tEXt`/`zTXt`/`iTXt` metadata chunks. The only metadata chunk type/key present was `tEXt` with key `Software` (Matplotlib version string); no private identifiers, essay fragments or record-level data were found in any PNG metadata or raw figure bytes.
- **Private storage:** all private inputs remain Git-ignored under `results/private/`; `git status` shows no private files staged or tracked.

## 6. Commit history verification

No history rewrite and no remote push occurred.

| Commit | Message / role |
| --- | --- |
| `a7180197b88191e372ab2a9be494ff41985c7c30` | Final T06 500-essay freeze prior to T07 analysis |
| `96a24cebe1f7393edc1495d2ede10b17913a7750` | `feat: add T07 final analysis and aggregate error diagnostics` (registered results, extended script outputs, initial reports) |
| `1a2ef569fd8199b4f97b3614126b7414db0d6ebd` | `docs: record T07 final statistical analysis and fallback amendment` (initial status documentation) |
| `f3097af98c52fc7350668596f46964a5ea5633b7` | `test: validate T07 human linkage checks and helpers` (refactor of existing human-reference validation into tested helper; additive synthetic tests; no frozen analysis code modified) |
| `f0837b8e40eabb06c1e04effe6e966ef068afd98` | `docs: complete T07 reports and reconcile narrative results` (missing hypothesis/human reports, corrected narrative wording, documentation/status updates) |
| Verification-report commit | This report is added in a separate commit immediately after `f0837b8e...`; its full hash is recorded in Git history and the final response. |

All public deliverable content is committed in the sequence above (this report in the final verification-report commit); no frozen inputs or outputs were altered after the deterministic reruns above. The qualitative manual evidence review remains unavailable because the Kaggle session expired before the evidence-review sample could be exported; no quotes, explanations or manual-review results were reconstructed or invented (see `results/experiment/T07_error_analysis.md` and `final_error_analysis.json`).
