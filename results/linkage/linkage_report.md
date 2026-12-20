# T01 Human-Rater Linkage and Privacy Audit (Public Aggregates)

No essay text, per-record identifier, raw-rater text or per-ID privacy flag appears in this report. Detailed linkage and quarantine ledgers are written only to Git-ignored `results/private/`.

## Raw rater file overview

| Metric | Value |
| --- | --- |
| Raw rows | 8890 |
| Rows with missing raw identifier | 2408 |
| Rows with non-missing identifier | 6482 |
| Unique non-missing identifiers | 6482 |
| Duplicate identifier values | 0 |
| Duplicate identifier rows | 0 |
| Raw non-missing IDs absent from final split | 14 |
| Final IDs absent from raw (development / test) | 14 / 0 |

## Identifier linkage by official split

| Split | Final rows | Linked | Missing raw link | Linkage rate |
| --- | --- | --- | --- | --- |
| development | 3911 | 3897 | 14 | 99.6420% |
| test | 2571 | 2571 | 0 | 100.0000% |
| combined | 6482 | 6468 | 14 | 99.7840% |

## Exact vs normalized text correspondence among linked records

| Split | Linked | Exact | Normalized only | Mismatch | Exact rate | Exact+normalized rate |
| --- | --- | --- | --- | --- | --- | --- |
| development | 3897 | 109 | 2512 | 1276 | 2.80% | 67.26% |
| test | 2571 | 78 | 1602 | 891 | 3.03% | 65.34% |

Normalization is lowercase + strip + collapse whitespace runs only; it does not alter spelling, punctuation or word order. Non-exact correspondence is flagged for provenance review and is not assumed to be an error or a rater stage.

## Individual raw average vs final released label

### Development

| Criterion | Comparable valid n | Equal n | Different n | Agreement rate | Mean |diff| | Max |diff| |
| --- | --- | --- | --- | --- | --- | --- |
| Cohesion | 3896 | 3815 | 81 | 97.9209% | 0.0123 | 1.00 |
| Syntax | 3896 | 3832 | 64 | 98.3573% | 0.0096 | 1.00 |
| Vocabulary | 3897 | 3858 | 39 | 98.9992% | 0.0054 | 1.00 |
| Phraseology | 3897 | 3822 | 75 | 98.0754% | 0.0118 | 1.00 |
| Grammar | 3897 | 3813 | 84 | 97.8445% | 0.0136 | 1.00 |
| Conventions | 3897 | 3808 | 89 | 97.7162% | 0.0128 | 1.00 |

### Test

| Criterion | Comparable valid n | Equal n | Different n | Agreement rate | Mean |diff| | Max |diff| |
| --- | --- | --- | --- | --- | --- | --- |
| Cohesion | 2571 | 2529 | 42 | 98.3664% | 0.0103 | 1.50 |
| Syntax | 2571 | 2522 | 49 | 98.0941% | 0.0109 | 1.00 |
| Vocabulary | 2571 | 2540 | 31 | 98.7942% | 0.0064 | 1.00 |
| Phraseology | 2571 | 2526 | 45 | 98.2497% | 0.0109 | 1.50 |
| Grammar | 2571 | 2525 | 46 | 98.2108% | 0.0105 | 1.00 |
| Conventions | 2571 | 2524 | 47 | 98.1719% | 0.0109 | 1.50 |

Raw average = arithmetic mean of the two individual raters on the same ID; comparison uses only records where both individual ratings are on the valid grid. It is a descriptive linkage check, not a human reliability benchmark.

## Invalid or missing raw individual ratings

| Scope | Rows | Any invalid analytic rating | Any missing analytic rating | Any invalid or missing |
| --- | --- | --- | --- | --- |
| all raw rows | 8890 | 27 | 0 | 27 |
| linked raw rows | 6468 | 2 | 0 | 2 |

Full per-column raw rating counts are in `results/linkage/linkage_summary.json`.

## Existing identifying-information flags (aggregate counts only)

| Scope | Flag 1 positive | Flag 2 positive | Both positive | Either positive |
| --- | --- | --- | --- | --- |
| all raw rows | 63 | 146 | 21 | 188 |
| linked development | 29 | 66 | 10 | 85 |
| linked test | 16 | 42 | 5 | 53 |

Flag presence is not proof that final released text contains identifying information. Flagged records are quarantined in the private ledger for manual review; no final privacy, licensing or external-processing determination is claimed.

## Preliminary eligibility audit

| Split | Final rows | Quarantined | Review required (not quarantined) | Preliminary clean | Not quarantined | Any review flag |
| --- | --- | --- | --- | --- | --- | --- |
| development | 3911 | 101 | 3708 | 102 | 3810 | 3795 |
| test | 2571 | 53 | 2447 | 71 | 2518 | 2497 |

Quarantine reason counts (non-exclusive):

| Split | Privacy flag | Missing raw link | Duplicate raw ID | Invalid/missing raw rating |
| --- | --- | --- | --- | --- |
| development | 85 | 14 | 0 | 2 |
| test | 53 | 0 | 0 | 0 |

Review flag reason counts (non-exclusive across all final records; a record may be quarantined and also carry provenance review flags):

| Split | Raw text not exact | Raw average disagrees with final label |
| --- | --- | --- |
| development | 3788 | 362 |
| test | 2493 | 218 |

## Verification against existing documentation (docs/04_Dataset_Audit_and_EDA.md)

| Finding | Documented | Observed | Matches |
| --- | --- | --- | --- |
| raw_rows | 8890 | 8890 | yes |
| raw_missing_identifier_rows | 2408 | 2408 | yes |
| raw_non_missing_identifier_rows | 6482 | 6482 | yes |
| raw_unique_non_missing_identifiers | 6482 | 6482 | yes |
| development_final_rows | 3911 | 3911 | yes |
| test_final_rows | 2571 | 2571 | yes |
| development_linked_rows | 3897 | 3897 | yes |
| test_linked_rows | 2571 | 2571 | yes |
| test_exact_text_matches | 78 | 78 | yes |
| test_equal_Cohesion | 2529 | 2529 | yes |
| test_equal_Syntax | 2522 | 2522 | yes |
| test_equal_Vocabulary | 2540 | 2540 | yes |
| test_equal_Phraseology | 2526 | 2526 | yes |
| test_equal_Grammar | 2525 | 2525 | yes |
| test_equal_Conventions | 2524 | 2524 | yes |
| test_flag_1_positive | 16 | 16 | yes |
| test_flag_2_positive | 42 | 42 | yes |
| test_flag_overlap_both | 5 | 5 | yes |
| test_flag_union_any | 53 | 53 | yes |

All documented linkage checks matched: **True**.

## Scope and limitations

- No final experimental human reliability benchmark (human-human QWK/MAE) was calculated.
- Automated linkage audits do not establish why raw/final texts differ or which rating stage is represented.
- Preliminary quarantine is not a final sampling exclusion list; final eligibility rules and held-out manifest remain unfrozen.
- Privacy, licensing and hosted-processing authorization remain unresolved by automated checks alone.
