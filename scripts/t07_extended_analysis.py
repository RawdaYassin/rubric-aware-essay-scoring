#!/usr/bin/env python3
"""T07 extended quantitative error/evidence analysis and publication artifacts.

Consumes the registered sealed T07 analysis output and the verified sealed worker
predictions. It does not run inference, alter the frozen methodology, or write
essay text, record keys, essay IDs, quotes, justifications or raw responses to
public outputs. Only aggregate diagnostics, tables and figures are written.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np

# The frozen packet was generated and scored with this prompt variant.
os.environ.setdefault("AES_PROMPT_VARIANT", "explicit_json_v2")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aes.canonical_json import canonical_json_sha256  # noqa: E402
from aes.data.privacy import (  # noqa: E402
    PrivacyViolationError,
    assert_public_payload_safe,
    write_public_json,
    write_public_text,
)
from aes.data.schema import CRITERIA, SCORE_GRID  # noqa: E402
from aes.experiment.analysis import mae, qwk  # noqa: E402
from aes.experiment.packet import verify_packet  # noqa: E402
from aes.rubrics.conditions import CONDITIONS  # noqa: E402

EXPECTED = {
    "unique_essays": 300,
    "scheduled_requests": 1200,
    "eligible_requests": 1192,
    "complete_three_arm": 296,
    "repeat_subset": 50,
}
PUBLISHED_KAPPA = {
    "Cohesion": 0.562,
    "Syntax": 0.559,
    "Vocabulary": 0.518,
    "Phraseology": 0.561,
    "Grammar": 0.593,
    "Conventions": 0.580,
}
COLORS = {
    "full": "#0072B2",
    "names": "#D55E00",
    "shuffled": "#009E73",
    "baseline": "#7F7F7F",
}
EXTRA_FORBIDDEN_KEYS = frozenset({
    "record_key",
    "request_id",
    "essay_id",
    "essay_text",
    "raw_response",
    "raw_responses",
    "raw_response_text",
    "raw_quotes",
    "justification",
    "justifications",
    "quotes",
    "quote",
    "rater1",
    "rater2",
    "writing_prompt",
    "text",
    "prompt",
})


def _assert_public_payload_safe(payload, *, context):
    """Apply the central guard plus T07-specific per-record key exclusions."""
    assert_public_payload_safe(payload, context=context)

    def walk(value, path):
        if isinstance(value, dict):
            for key, child in value.items():
                child_path = f"{path}.{key}" if path else str(key)
                if str(key) in EXTRA_FORBIDDEN_KEYS:
                    raise PrivacyViolationError(
                        f"{context}: forbidden per-record key {key!r} at {child_path}"
                    )
                walk(child, child_path)
        elif isinstance(value, (list, tuple)):
            for index, item in enumerate(value):
                walk(item, f"{path}[{index}]")

    walk(payload, "")


def _assert_no_private_identifiers(text, private_identifiers, *, context):
    for identifier in private_identifiers:
        if identifier in text:
            raise PrivacyViolationError(
                f"{context}: private identifier material detected in public output"
            )


def _num(x):
    x = float(x)
    return x if math.isfinite(x) else None


def _ci(x):
    x = np.asarray(x, dtype=float)
    valid = np.isfinite(x)
    undefined = int((~valid).sum())
    return {
        "lower": float(np.percentile(x[valid], 2.5)) if valid.any() else None,
        "upper": float(np.percentile(x[valid], 97.5)) if valid.any() else None,
        "undefined": undefined,
        "replicates": int(len(x)),
        "unstable": bool(undefined / len(x) > 0.01),
    }


def _valid(a):
    a = np.asarray(a, dtype=float)
    if a.ndim != 2 or a.shape[1] != 6 or len(a) == 0 or not np.isin(a, SCORE_GRID).all():
        raise ValueError("Expected nonempty n x 6 score matrix on the frozen grid")
    return a


def _spearman(x, y):
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    if len(x) != len(y) or len(x) == 0:
        raise ValueError("Invalid Spearman inputs")

    def rank(v):
        order = np.argsort(v, kind="mergesort")
        r = np.empty(len(v), dtype=float)
        sv = v[order]
        i = 0
        while i < len(v):
            j = i + 1
            while j < len(v) and sv[j] == sv[i]:
                j += 1
            r[order[i:j]] = (i + j - 1) / 2.0
            i = j
        return r

    rx, ry = rank(x), rank(y)
    if rx.std() == 0 or ry.std() == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def _bootstrap_paired(y, a, b, *, B=10000, seed=2027):
    """Joint essay bootstrap; QWK difference (a-b) and MAE difference (b-a)."""
    rng = np.random.default_rng(seed)
    dq, da = [], []
    for start in range(0, B, 128):
        m = min(128, B - start)
        idx = rng.integers(0, len(y), size=(m, len(y)))
        yy = y[idx]
        aa = a[idx]
        bb = b[idx]
        dq.append(qwk(yy, aa) - qwk(yy, bb))
        da.append(mae(yy, bb) - mae(yy, aa))
    dq = np.concatenate(dq)
    da = np.concatenate(da)
    return {
        "delta_macro_qwk": float(np.nanmean(qwk(y, a) - qwk(y, b))),
        "delta_qwk_ci": _ci(dq.mean(axis=1)),
        "delta_macro_mae_baseline_minus_condition": float(mae(y, b).mean() - mae(y, a).mean()),
        "delta_mae_ci": _ci(da.mean(axis=1)),
        "criteria": {
            c: {
                "delta_qwk": _num(qwk(y, a)[i] - qwk(y, b)[i]),
                "delta_qwk_ci": _ci(dq[:, i]),
                "delta_mae_baseline_minus_condition": _num(mae(y, b)[i] - mae(y, a)[i]),
                "delta_mae_ci": _ci(da[:, i]),
            }
            for i, c in enumerate(CRITERIA)
        },
    }


def _distribution_summary(values):
    values = np.asarray(values, dtype=float)
    q = np.percentile(values, [0, 25, 50, 75, 90, 95, 99, 100])
    return {
        "n": int(len(values)),
        "mean": float(values.mean()),
        "sd": float(values.std(ddof=0)),
        "min": float(q[0]),
        "q25": float(q[1]),
        "median": float(q[2]),
        "q75": float(q[3]),
        "q90": float(q[4]),
        "q95": float(q[5]),
        "q99": float(q[6]),
        "max": float(q[7]),
    }


def _fmt(x, digits=4):
    if x is None:
        return "NA"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, int):
        return str(x)
    if isinstance(x, float):
        if abs(x) < 5e-13:
            x = 0.0
        return f"{x:.{digits}f}"
    return str(x)


def _ci_fmt(ci, digits=4):
    if not ci or ci.get("lower") is None:
        return "NA"
    return f"[{_fmt(ci['lower'], digits)}, {_fmt(ci['upper'], digits)}]"


def _md_cell(value):
    text = _fmt(value) if not isinstance(value, str) else value
    return text.replace("\r\n", " ").replace("\n", " ").replace("|", "\\|")


def _md_table(headers, rows):
    lines = [
        "| " + " | ".join(_md_cell(h) for h in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_md_cell(v) for v in row) + " |")
    return "\n".join(lines) + "\n"


def _common_note():
    return (
        "Bootstrap intervals are nominal 95% percentile intervals from 10,000 joint "
        "essay-resampling replicates; they are not familywise-adjusted. Confirmatory "
        "contrasts use 10,000 paired vector permutations and Holm correction across H1/H2."
    )


def _validate_human_reference(human, gold):
    """Validate the verified human-reference linkage and return its row count."""
    if human is None:
        return 0
    if (
        human.get("packet_sha256") != gold.get("packet_sha256")
        or human.get("verified_linkage") is not True
    ):
        raise ValueError("Human reference binding mismatch")
    if not isinstance(human.get("rows"), list):
        raise ValueError("Human reference rows missing")
    gold_by_key = {r["record_key"]: r for r in gold["rows"]}
    seen_human = set()
    for row in human["rows"]:
        key = row.get("record_key")
        if key in seen_human or key not in gold_by_key:
            raise ValueError("Invalid or duplicate human-reference linkage key")
        r1 = row.get("rater1")
        r2 = row.get("rater2")
        if not isinstance(r1, list) or not isinstance(r2, list) or len(r1) != 6 or len(r2) != 6:
            raise ValueError("Human-reference rater score shape mismatch")
        if not all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and v in SCORE_GRID
            for v in (*r1, *r2)
        ):
            raise ValueError("Human-reference rater scores off the frozen grid")
        if any(
            abs((a + b) / 2.0 - g) > 1e-9
            for a, b, g in zip(r1, r2, gold_by_key[key]["scores"])
        ):
            raise ValueError("Human-reference rater average disagrees with sealed gold")
        seen_human.add(key)
    return len(seen_human)


def _load_and_validate(args):
    packet = json.loads(args.packet.read_text())
    verify_packet(packet)
    gold = json.loads(args.gold.read_text())
    pred = json.loads(args.predictions.read_text())
    if gold.get("scope") != "test" or pred.get("scope") != "test":
        raise ValueError("T07 requires sealed held-out test artifacts")
    if gold["packet_sha256"] != pred["packet_sha256"] or gold["packet_sha256"] != packet["packet_sha256"]:
        raise ValueError("Packet binding mismatch")
    if gold.get("criteria") != list(CRITERIA) or pred.get("criteria") != list(CRITERIA):
        raise ValueError("Criterion order mismatch")
    if canonical_json_sha256({k: v for k, v in pred.items() if k != "prediction_sha256"}) != pred.get("prediction_sha256"):
        raise ValueError("Prediction digest mismatch")
    if canonical_json_sha256({k: v for k, v in gold.items() if k != "gold_sha256"}) != gold.get("gold_sha256"):
        raise ValueError("Gold digest mismatch")
    if pred.get("execution_scope") != "kaggle_fallback_300":
        raise ValueError("T07 analysis is bound to the predesignated kaggle_fallback_300 scope")
    if pred.get("completed_workers") != [0, 1] or not pred.get("operational_fallback_reason"):
        raise ValueError("Operational fallback binding missing")
    fallback = set(gold.get("kaggle_fallback_keys", []))
    if len(fallback) != EXPECTED["unique_essays"]:
        raise ValueError("Fallback key count mismatch")
    gold_rows = [r for r in gold["rows"] if r["record_key"] in fallback]
    if len(gold_rows) != EXPECTED["unique_essays"]:
        raise ValueError("Fallback gold rows mismatch")
    repeat_keys = set(gold["repeat_keys"])
    if len(repeat_keys) != EXPECTED["repeat_subset"] or not repeat_keys.issubset(fallback):
        raise ValueError("Repeat subset mismatch")
    gd = {r["record_key"]: r for r in gold_rows}
    if len(gd) != len(gold_rows):
        raise ValueError("Duplicate gold keys")
    table = {}
    for row in pred["rows"]:
        k = row["record_key"]
        c = row["condition"]
        r = row["repeat"]
        if k not in gd or c not in CONDITIONS or r not in (1, 2, 3) or (k, c, r) in table:
            raise ValueError("Prediction row not in frozen fallback schedule")
        if row["eligible"]:
            _valid([row["scores"]])
        elif row["scores"] is not None:
            raise ValueError("Ineligible prediction contains scores")
        table[k, c, r] = row
    keys = sorted(gd)
    if any((k, c, 1) not in table for k in keys for c in CONDITIONS):
        raise ValueError("Incomplete run-1 schedule")
    repeat2 = {k for k, c, r in table if r == 2}
    repeat3 = {k for k, c, r in table if r == 3}
    if repeat2 != repeat3 or repeat2 != repeat_keys or any(
        (k, c, r) not in table for k in repeat_keys for c in CONDITIONS for r in (1, 2, 3)
    ):
        raise ValueError("Repeat schedule mismatch")
    scheduled = len(pred["rows"])
    eligible = sum(bool(r["eligible"]) for r in pred["rows"])
    complete = {
        k
        for k in keys
        if all(table[k, c, 1]["eligible"] for c in CONDITIONS)
    }
    observed = {
        "unique_essays": len(keys),
        "scheduled_requests": scheduled,
        "eligible_requests": eligible,
        "complete_three_arm": len(complete),
        "repeat_subset": len(repeat2),
    }
    if observed != EXPECTED:
        raise ValueError(f"Expected execution summary {EXPECTED}, observed {observed}")
    final_analysis = json.loads(args.final_analysis.read_text())
    if final_analysis.get("sample_n") != 300 or final_analysis.get("execution_scope") != "kaggle_fallback_300":
        raise ValueError("Registered final analysis binding mismatch")
    execution = json.loads(args.execution_report.read_text())
    if execution.get("packet_sha256") != packet["packet_sha256"] or execution.get("execution_scope") != "kaggle_fallback_300":
        raise ValueError("Execution report binding mismatch")
    human = None
    if args.human_reference and args.human_reference.exists():
        human = json.loads(args.human_reference.read_text())
        _validate_human_reference(human, gold)
    return packet, gold, pred, gd, table, keys, repeat_keys, final_analysis, execution, human


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--packet", type=Path, required=True)
    p.add_argument("--gold", type=Path, required=True)
    p.add_argument("--predictions", type=Path, required=True)
    p.add_argument("--final-analysis", type=Path, required=True)
    p.add_argument("--execution-report", type=Path, required=True)
    p.add_argument("--human-reference", type=Path)
    p.add_argument("--dev-lengths", type=Path, default=ROOT / "results/eda/tables/essay_lengths.json")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--tables-dir", type=Path, required=True)
    p.add_argument("--figures-dir", type=Path, required=True)
    args = p.parse_args()
    packet, gold, pred, gd, table, keys, repeat_keys, final_analysis, execution, human = _load_and_validate(args)
    fallback_reason = pred["operational_fallback_reason"]
    private_identifiers = tuple(sorted(
        {str(r["record_key"]) for r in gold["rows"]}
        | {str(r["request_id"]) for r in pred["rows"]}
        | {str(r["essay_id"]) for r in gold["rows"]}
    ))

    def emit_json(path, payload):
        _assert_public_payload_safe(payload, context=str(path))
        rendered = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        _assert_no_private_identifiers(
            rendered, private_identifiers, context=str(path)
        )
        write_public_json(path, payload)

    def emit_text(path, text):
        _assert_no_private_identifiers(text, private_identifiers, context=str(path))
        write_public_text(path, text)

    # ------------------------------------------------------------------ helpers
    def eligible_keys(c, r=1):
        return [k for k in keys if table[k, c, r]["eligible"]]

    def arrays(ks, *arms):
        chosen = sorted(ks)
        return (
            np.array([gd[k]["scores"] for k in chosen], dtype=float),
            *(
                np.array([table[k, c, r]["scores"] for k in chosen], dtype=float)
                for c, r in arms
            ),
        )

    ALL_RUN1 = {c: eligible_keys(c, 1) for c in CONDITIONS}
    COMMON = sorted(set.intersection(*(set(ALL_RUN1[c]) for c in CONDITIONS)))

    # --------------------------------------------------------- execution summary
    by_condition_all = {}
    by_repeat_condition = {}
    for c in CONDITIONS:
        rows_all = [row for row in pred["rows"] if row["condition"] == c]
        by_condition_all[c] = {
            "scheduled": len(rows_all),
            "eligible": sum(bool(r["eligible"]) for r in rows_all),
            "schema_compliant": sum(bool(r["schema_compliant"]) for r in rows_all),
            "auxiliary_valid": sum(bool(r["auxiliary_valid"]) for r in rows_all),
            "all_six_evidence_exact": sum(
                bool(r["eligible"] and r["evidence_exact"] and all(r["evidence_exact"])) for r in rows_all
            ),
        }
        for rep in (1, 2, 3):
            rows = [row for row in pred["rows"] if row["condition"] == c and row["repeat"] == rep]
            by_repeat_condition[f"{c}_run{rep}"] = {
                "scheduled": len(rows),
                "eligible": sum(bool(r["eligible"]) for r in rows),
                "schema_compliant": sum(bool(r["schema_compliant"]) for r in rows),
                "auxiliary_valid": sum(bool(r["auxiliary_valid"]) for r in rows),
                "all_six_evidence_exact": sum(
                    bool(r["eligible"] and r["evidence_exact"] and all(r["evidence_exact"])) for r in rows
                ),
            }
    ineligible_rows = [row for row in pred["rows"] if not row["eligible"]]
    eligible_rows = [row for row in pred["rows"] if row["eligible"]]
    ineligible_by_condition = {
        c: sum(1 for r in ineligible_rows if r["condition"] == c) for c in CONDITIONS
    }
    ineligible_sets_by_repeat = {
        rep: {r["record_key"] for r in ineligible_rows if int(r["repeat"]) == rep}
        for rep in (1, 2, 3)
    }
    ineligible_essays_all_three_runs = set.intersection(
        ineligible_sets_by_repeat[1],
        ineligible_sets_by_repeat[2],
        ineligible_sets_by_repeat[3],
    )
    ineligible_essays_run1_only = (
        ineligible_sets_by_repeat[1]
        - ineligible_sets_by_repeat[2]
        - ineligible_sets_by_repeat[3]
    )
    regenerated_rows = [row for row in pred["rows"] if int(row.get("regenerations", 0)) > 0]
    first_attempt_eligible_rows = [
        row for row in eligible_rows if int(row.get("attempt_count", 1)) == 1
    ]
    recovered_rows = [
        row
        for row in eligible_rows
        if int(row.get("regenerations", 0)) > 0 or int(row.get("attempt_count", 1)) > 1
    ]
    failed_after_regeneration_rows = [
        row
        for row in ineligible_rows
        if int(row.get("regenerations", 0)) > 0 or int(row.get("attempt_count", 1)) > 1
    ]
    failure_code_events_all = collections.Counter()
    failure_code_events_ineligible = collections.Counter()
    for row in pred["rows"]:
        for code, count in row.get("failure_codes", {}).items():
            failure_code_events_all[code] += int(count)
            if not row["eligible"]:
                failure_code_events_ineligible[code] += int(count)
    execution_summary = {
        "scope": pred["scope"],
        "execution_scope": pred["execution_scope"],
        "planned_sample_n": pred["planned_sample_n"],
        "sample_n": len(keys),
        "completed_workers": pred["completed_workers"],
        "scheduled_requests": len(pred["rows"]),
        "eligible_requests": sum(bool(r["eligible"]) for r in pred["rows"]),
        "complete_three_arm_n": len(COMMON),
        "complete_three_arm_coverage": len(COMMON) / len(keys),
        "repeat_subset_n": len(repeat_keys),
        "operational_fallback_reason": fallback_reason,
        "fallback_policy": (
            "Predesignated sealed 300-essay Kaggle contingency (workers 0+1) selected only for "
            "recorded operational failure before inspecting scores; no post-result switching."
        ),
        "ineligible_request_count": len(ineligible_rows),
        "ineligible_unique_essay_count": len({r["record_key"] for r in ineligible_rows}),
        "ineligible_by_condition": ineligible_by_condition,
        "ineligible_by_repeat": {
            str(rep): len(ineligible_sets_by_repeat[rep]) for rep in (1, 2, 3)
        },
        "ineligible_essays_all_three_runs": len(ineligible_essays_all_three_runs),
        "ineligible_essays_run1_only": len(ineligible_essays_run1_only),
        "attempt_outcomes": {
            "requests_with_attempt_count_1": sum(
                1 for r in pred["rows"] if int(r.get("attempt_count", 1)) == 1
            ),
            "requests_with_attempt_count_2": sum(
                1 for r in pred["rows"] if int(r.get("attempt_count", 1)) == 2
            ),
            "first_attempt_eligible_requests": len(first_attempt_eligible_rows),
            "regenerated_requests": len(regenerated_rows),
            "recovered_after_regeneration": len(recovered_rows),
            "failed_after_regeneration": len(failed_after_regeneration_rows),
            "transport_retry_requests": sum(
                1 for r in pred["rows"] if int(r.get("transport_retries", 0)) > 0
            ),
            "note": (
                "attempt_count counts the initial attempt plus any bounded identical-prompt regeneration. "
                f"{len(regenerated_rows)} requests were regenerated; {len(recovered_rows)} recovered after "
                f"regeneration and {len(failed_after_regeneration_rows)} still failed. "
                f"{sum(1 for r in pred['rows'] if int(r.get('transport_retries', 0)) > 0)} requests had transport retries."
            ),
        },
        "failure_code_events_all_requests_across_attempts": dict(sorted(failure_code_events_all.items())),
        "ineligible_failure_code_events_across_attempts": dict(sorted(failure_code_events_ineligible.items())),
        "regenerations": int(execution.get("regenerations", 0)),
        "transport_retries": int(execution.get("transport_retries", 0)),
        "timing": {
            "worker_recorded_seconds_lower_bound": execution.get("worker_recorded_seconds_lower_bound"),
            "max_recorded_minutes_lower_bound": (
                max(execution["worker_recorded_seconds_lower_bound"]) / 60.0
                if execution.get("worker_recorded_seconds_lower_bound")
                else None
            ),
            "usable_requests_per_minute_estimate": execution.get("usable_requests_per_minute_estimate"),
            "timing_note": execution.get("timing_note"),
        },
        "identity": {
            "packet_sha256": packet["packet_sha256"],
            "manifest_sha256": packet["manifest_sha256"],
            "configuration_sha256": packet["configuration_sha256"],
            "model_key": packet["model_key"],
            "model_revision": packet["model_revision"],
            "prompt_variant": packet["prompt_variant"],
            "screen_sha256": packet["screen_sha256"],
            "batch_size": packet["batch_size"],
            "workers": packet["workers"],
        },
        "by_condition_all_runs": by_condition_all,
        "by_repeat_condition": by_repeat_condition,
    }

    # ----------------------------------------------------------- hypotheses
    hypotheses = {}
    for key, label, contrast in (
        ("H1", "H1_descriptor_usefulness", "full_vs_names"),
        ("H2", "H2_semantic_alignment", "full_vs_shuffled"),
    ):
        src = final_analysis["primary"][contrast]
        supported = bool(src.get("hypothesis_supported"))
        ci = src["delta_qwk_ci"]
        lower = src["delta_qwk_ci"]["lower"]
        upper = src["delta_qwk_ci"]["upper"]
        if label.startswith("H1"):
            if supported and src["delta_macro_qwk"] > 0 and lower is not None and lower >= 0.05:
                conclusion = (
                    "Supported under the registered directional permutation test and Holm correction; "
                    "the nominal 95% CI lies above zero and above the prespecified +0.05 practical threshold."
                )
            elif supported:
                conclusion = "Supported by the registered test; practical threshold not fully established by CI."
            else:
                conclusion = "Not supported under the registered decision rule."
        else:
            if upper is not None and upper < 0:
                conclusion = (
                    "Not supported; the point estimate is negative and the nominal 95% CI lies entirely "
                    "below zero, contradicting the hypothesized positive direction at the nominal CI level. "
                    "No evidence that the full rubric outperforms the shuffled rubric."
                )
            elif supported:
                conclusion = "Supported under the registered directional test."
            else:
                conclusion = "Not established under the registered interpretation rules."
        hypotheses[label] = {
            "hypothesis": (
                "Correctly aligned full rubric produces higher macro-average six-criterion QWK than criterion names only."
                if key == "H1"
                else "Correctly aligned full rubric produces higher macro-average six-criterion QWK than shuffled rubric."
            ),
            "contrast": f"full_vs_{contrast.split('_vs_')[1]}",
            "paired_n": src["n"],
            "paired_coverage": src["paired_coverage"],
            "coverage_gate_passed": src["coverage_gate_passed"],
            "delta_macro_qwk": src["delta_macro_qwk"],
            "delta_qwk_ci_nominal_95": ci,
            "delta_macro_mae": src["delta_macro_mae"],
            "delta_mae_ci_nominal_95": src["delta_mae_ci"],
            "p_one_sided": src["p_one_sided"],
            "holm_p": src["holm_p"],
            "permutation_replicates": src["permutations"],
            "permutation_undefined": src["permutation_undefined"],
            "permutation_unstable": src["permutation_unstable"],
            "practical_threshold_delta_0_05": 0.05,
            "estimated_effect_reaches_practical_threshold": bool(src["delta_macro_qwk"] >= 0.05),
            "nominal_ci_lower_ge_practical_threshold": bool(lower is not None and lower >= 0.05),
            "nominal_ci_entirely_below_zero": bool(upper is not None and upper < 0),
            "hypothesis_supported": supported,
            "conclusion": conclusion,
        }

    # ------------------------------------------------------ baseline comparison
    dev_lengths = json.loads(args.dev_lengths.read_text())
    length_quantiles = dev_lengths["development"]["computed_whitespace_words"]["quantiles"]
    baseline_vec = np.array(gold["mean_baseline"], dtype=float)
    baseline_comparison = {
        "baseline": "Mean of development labels per criterion (fixed six-criterion vector; clipped/grid-valid).",
        "development_baseline_n": gold.get("baseline_development_n"),
        "mean_baseline_values": {c: float(baseline_vec[i]) for i, c in enumerate(CRITERIA)},
        "overall_fallback_300": final_analysis["mean_baseline_all"],
        "common_three_arm_n": final_analysis["three_arm_complete_sensitivity"]["mean_baseline"]["n"],
        "common_three_arm_metrics": final_analysis["three_arm_complete_sensitivity"]["mean_baseline"],
        "paired_bootstrap_condition_vs_baseline": {},
        "note": (
            "delta_macro_qwk = QWK(condition) - QWK(baseline); delta_macro_mae_baseline_minus_condition = "
            "MAE(baseline) - MAE(condition), so positive MAE difference means the condition has lower error "
            "than the baseline. These are descriptive secondary comparisons without permutation p-values."
        ),
    }
    for c in CONDITIONS:
        ks = ALL_RUN1[c]
        y, pc = arrays(ks, (c, 1))
        base = np.tile(baseline_vec, (len(ks), 1))
        baseline_comparison["paired_bootstrap_condition_vs_baseline"][c] = _bootstrap_paired(
            y, pc, base, B=10000, seed=2027
        )

    # --------------------------------------------------- error by criterion
    error_by_criterion = {}
    for c in CONDITIONS:
        ks = ALL_RUN1[c]
        y, pc = arrays(ks, (c, 1))
        err = pc - y
        ae = np.abs(err)
        per = {}
        for j, t in enumerate(CRITERIA):
            e = ae[:, j]
            per[t] = {
                "n_cells": int(len(e)),
                "mae": float(e.mean()),
                "signed_error": float(err[:, j].mean()),
                "rmse": float(np.sqrt(np.mean(err[:, j] ** 2))),
                "exact_agreement": float(np.mean(e == 0)),
                "within_half_point": float(np.mean(e <= 0.5)),
                "predicted_mean": float(pc[:, j].mean()),
                "predicted_sd": float(pc[:, j].std(ddof=0)),
                "gold_mean": float(y[:, j].mean()),
                "gold_sd": float(y[:, j].std(ddof=0)),
                "predicted_min": float(pc[:, j].min()),
                "predicted_max": float(pc[:, j].max()),
                "error_magnitude_counts": {
                    "0": int(np.sum(e == 0)),
                    "0.5": int(np.sum(e == 0.5)),
                    "1.0": int(np.sum(e == 1.0)),
                    "1.5": int(np.sum(e == 1.5)),
                    ">=2.0": int(np.sum(e >= 2.0)),
                },
            }
        smaller_sd = all(v["predicted_sd"] < v["gold_sd"] for v in per.values())
        negative_signed = all(v["signed_error"] < 0 for v in per.values())
        error_by_criterion[c] = {
            "n_essays": len(ks),
            "criteria": per,
            "all_criteria_predicted_sd_below_gold_sd": bool(smaller_sd),
            "all_criteria_signed_error_negative": bool(negative_signed),
            "prediction_compression_note": (
                "Predicted SD is smaller than gold SD for every criterion; signed errors are negative "
                "for all criteria, indicating systematic under-scoring toward the lower-middle range."
                if smaller_sd and negative_signed
                else "Predicted score spread and signed-error direction vary by criterion."
            ),
        }

    # -------------------------------------------------- error by score level
    error_by_score_level = {"aggregate_across_criteria": {}, "per_criterion_reference": "final_analysis.error_by_criterion_gold_level"}
    for c in CONDITIONS:
        ks = ALL_RUN1[c]
        y, pc = arrays(ks, (c, 1))
        err = pc - y
        ae = np.abs(err)
        levels = {}
        for s in SCORE_GRID:
            mask = y == s
            n = int(mask.sum())
            if n == 0:
                levels[str(s)] = {"n_criterion_cells": 0}
                continue
            vals = pc[mask]
            levels[str(s)] = {
                "n_criterion_cells": n,
                "gold_level": float(s),
                "mae": float(ae[mask].mean()),
                "signed_error": float(err[mask].mean()),
                "mean_predicted": float(vals.mean()),
                "exact_agreement": float(np.mean(np.abs(err[mask]) == 0)),
                "within_half_point": float(np.mean(np.abs(err[mask]) <= 0.5)),
                "under_scored_rate": float(np.mean(err[mask] < 0)),
                "over_scored_rate": float(np.mean(err[mask] > 0)),
            }
        error_by_score_level["aggregate_across_criteria"][c] = levels
    sparse_counts = [
        error_by_score_level["aggregate_across_criteria"][c][s]["n_criterion_cells"]
        for c in CONDITIONS
        for s in ("1.0", "1.5")
    ]
    error_by_score_level["sparse_tail_note"] = (
        "All nine gold levels are retained. Gold levels 1.0 and 1.5 are very sparse "
        f"({min(sparse_counts)}-{max(sparse_counts)} criterion cells per level per condition); "
        "their estimates are unstable and reported descriptively."
    )

    # ------------------------------------------------------ error by essay
    records = {r["record_key"]: r for r in packet["records"]}
    prompt_by_key = {k: records[k]["writing_prompt"] for k in keys}
    prompt_counts = collections.Counter(prompt_by_key[k] for k in keys)

    def essay_summary(ks, c):
        y, pc = arrays(ks, (c, 1))
        err = pc - y
        ae = np.abs(err)
        em = ae.mean(axis=1)
        emax = ae.max(axis=1)
        esign = err.mean(axis=1)
        return {
            "n_essays": int(len(ks)),
            "essay_mean_absolute_error": _distribution_summary(em),
            "essay_max_absolute_error": _distribution_summary(emax),
            "essay_mean_signed_error": _distribution_summary(esign),
            "essay_threshold_counts": {
                "all_six_exact": int(np.sum(emax == 0)),
                "mean_abs_error_le_0_5": int(np.sum(em <= 0.5)),
                "mean_abs_error_le_1_0": int(np.sum(em <= 1.0)),
                "mean_abs_error_gt_1_5": int(np.sum(em > 1.5)),
                "max_abs_error_ge_1_5": int(np.sum(emax >= 1.5)),
                "max_abs_error_ge_2_0": int(np.sum(emax >= 2.0)),
                "max_abs_error_ge_2_5": int(np.sum(emax >= 2.5)),
            },
            "n_criteria_with_error_ge_2_per_essay_distribution": {
                str(k): int(v)
                for k, v in sorted(collections.Counter((ae >= 2.0).sum(axis=1).tolist()).items())
            },
        }

    error_by_essay = {
        "per_condition": {c: essay_summary(ALL_RUN1[c], c) for c in CONDITIONS},
        "common_three_arm": {
            "n_essays": len(COMMON),
            "per_condition": {c: essay_summary(COMMON, c) for c in CONDITIONS},
        },
    }
    # Condition score shifts per essay on the common complete set.
    yc, pfull, pnames, pshuf = arrays(COMMON, ("full", 1), ("names", 1), ("shuffled", 1))
    shifts = {}
    for a_name, a, b_name, b in (
        ("full_minus_names", pfull, "names", pnames),
        ("full_minus_shuffled", pfull, "shuffled", pshuf),
        ("names_minus_shuffled", pnames, "shuffled", pshuf),
    ):
        d = np.abs(a - b).mean(axis=1)
        identical = int(np.sum(np.all(a == b, axis=1)))
        shifts[a_name] = {
            "mean_absolute_criterion_shift_per_essay": _distribution_summary(d),
            "essays_with_identical_six_criterion_vectors": identical,
            "essays_with_identical_six_criterion_vectors_rate": identical / len(COMMON),
        }
    error_by_essay["condition_shifts_common_three_arm"] = shifts

    # Development-derived essay-length quartile bins (whitespace word counts).
    q25 = float(length_quantiles["q25"])
    q50 = float(length_quantiles["q50"])
    q75 = float(length_quantiles["q75"])
    length_edges = [(-math.inf, q25, "<=q25"), (q25, q50, "(q25,q50]"), (q50, q75, "(q50,q75]"), (q75, math.inf, ">q75")]
    length_bins = {}
    for c in CONDITIONS:
        ks = ALL_RUN1[c]
        y, pc = arrays(ks, (c, 1))
        ae = np.abs(pc - y)
        words = np.array([gd[k]["essay_words"] for k in ks], dtype=float)
        bins = {}
        for lo, hi, label in length_edges:
            mask = (words > lo) & (words <= hi)
            if not mask.any():
                bins[label] = {"n_essays": 0}
                continue
            bins[label] = {
                "n_essays": int(mask.sum()),
                "range_words": [None if math.isinf(lo) else lo, None if math.isinf(hi) else hi],
                "mean_words": float(words[mask].mean()),
                "mae": float(ae[mask].mean()),
                "mean_essay_abs_error": float(ae[mask].mean(axis=1).mean()),
            }
        length_bins[c] = bins
    error_by_essay["length_bins"] = {
        "definition": "Gold essay_words (verified equal to whitespace token count) binned at development-derived quartiles.",
        "development_quantiles": {"q25": q25, "q50": q50, "q75": q75},
        "by_condition": length_bins,
    }

    # Prompt-topic bins: prompts with >=10 fallback essays shown; smaller pooled.
    prompt_bins = {}
    for c in CONDITIONS:
        ks = ALL_RUN1[c]
        y, pc = arrays(ks, (c, 1))
        ae = np.abs(pc - y)
        groups = collections.defaultdict(list)
        for idx, k in enumerate(ks):
            prompt = prompt_by_key[k]
            label = prompt if prompt_counts[prompt] >= 10 else "Other prompts (<10 essays each)"
            groups[label].append(idx)
        prompt_bins[c] = {
            label: {
                "n_essays": len(idxs),
                "mae": float(ae[idxs].mean()),
                "mean_essay_abs_error": float(ae[idxs].mean(axis=1).mean()),
            }
            for label, idxs in sorted(groups.items(), key=lambda item: (-len(item[1]), item[0]))
        }
    error_by_essay["prompt_bins"] = {
        "definition": "Generic ELLIPSE writing-prompt topics; topics with <10 essays in the fallback pool pooled as Other.",
        "fallback_prompt_count": len(prompt_counts),
        "by_condition": prompt_bins,
    }

    # Exploratory lexical diversity correlation from local packet text (not exported).
    token_re = re.compile(r"[a-z0-9']+")
    ttr_by_key = {}
    for k in keys:
        toks = token_re.findall(records[k]["essay_text"].lower())
        ttr_by_key[k] = len(set(toks)) / len(toks) if toks else None
    lexical = {}
    for c in CONDITIONS:
        ks = ALL_RUN1[c]
        y, pc = arrays(ks, (c, 1))
        ae = np.abs(pc - y).mean(axis=1)
        ttr = np.array([ttr_by_key[k] for k in ks], dtype=float)
        words = np.array([gd[k]["essay_words"] for k in ks], dtype=float)
        lexical[c] = {
            "spearman_essay_mean_abs_error_vs_length_words": _spearman(ae, words),
            "spearman_essay_mean_abs_error_vs_type_token_ratio": _spearman(ae, ttr),
        }
    error_by_essay["exploratory_text_features"] = {
        "definition": "Type-token ratio = unique lowercase [a-z0-9'] tokens / all tokens from sealed packet text; descriptive only.",
        "by_condition": lexical,
    }

    # ------------------------------------------------------ confidence analysis
    confidence_bins = [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0000001)]
    confidence_analysis = {
        "definition": (
            "Criterion-level self-reported confidence in the fixed bins [0,.2), [.2,.4), [.4,.6), "
            "[.6,.8), [.8,1.0]. The within-half-point event is an operational diagnostic, not a validated "
            "probability calibration claim."
        ),
        "bins": {},
        "high_confidence_severe_error_definition": "confidence >= 0.8 and absolute error >= 2.0 score points",
    }
    for c in CONDITIONS:
        ks = ALL_RUN1[c]
        y, pc = arrays(ks, (c, 1))
        rows = [table[k, c, 1] for k in ks]
        conf = np.array([r["confidence"] for r in rows], dtype=float)
        if not np.isfinite(conf).all():
            raise ValueError("Non-finite confidence in eligible rows")
        ae = np.abs(pc - y)
        bins = []
        ece = 0.0
        for lo, hi in confidence_bins:
            mask = (conf >= lo) & (conf < (hi if hi <= 1.0 else hi))
            n = int(mask.sum())
            if n == 0:
                bins.append({"lower": lo, "upper": min(hi, 1.0), "n_cells": 0})
                continue
            within = float(np.mean(ae[mask] <= 0.5))
            mean_conf = float(conf[mask].mean())
            gap = mean_conf - within
            ece += (n / conf.size) * abs(gap)
            bins.append(
                {
                    "lower": lo,
                    "upper": min(hi, 1.0),
                    "n_cells": n,
                    "fraction_cells": n / conf.size,
                    "mean_confidence": mean_conf,
                    "mae": float(ae[mask].mean()),
                    "exact_agreement": float(np.mean(ae[mask] == 0)),
                    "within_half_point": within,
                    "calibration_gap_mean_confidence_minus_within_half_point": gap,
                }
            )
        high_mask = conf >= 0.8
        severe_mask = high_mask & (ae >= 2.0)
        confidence_analysis["bins"][c] = {
            "n_cells": int(conf.size),
            "n_records": len(rows),
            "mean_confidence": float(conf.mean()),
            "confidence_min": float(conf.min()),
            "confidence_max": float(conf.max()),
            "unique_confidence_values": sorted({float(v) for v in conf.ravel()}),
            "bins": bins,
            "exploratory_ece_within_half_point": float(ece),
            "high_confidence_cells": int(high_mask.sum()),
            "high_confidence_severe_error_cells": int(severe_mask.sum()),
            "high_confidence_severe_error_rate_among_high_confidence": (
                float(severe_mask.sum() / high_mask.sum()) if high_mask.any() else None
            ),
            "high_confidence_severe_error_fraction_all_cells": float(severe_mask.sum() / conf.size),
            "spearman_confidence_vs_abs_error": _spearman(conf, ae),
            "spearman_confidence_vs_gold_score": _spearman(conf, y),
            "spearman_confidence_vs_predicted_score": _spearman(conf, pc),
        }
    confidence_analysis["observed_confidence_range"] = {
        c: {
            "min": confidence_analysis["bins"][c]["confidence_min"],
            "max": confidence_analysis["bins"][c]["confidence_max"],
        }
        for c in CONDITIONS
    }

    # ---------------------------------------------- exact quote validation
    exact_quote_validation = {
        "source": "Sealed worker bundle criterion-level evidence_exact booleans.",
        "measurement_note": (
            "Each eligible record carries one boolean per criterion (evidence_exact) indicating whether that "
            "criterion's quote array was valid and every quote occurred verbatim in the essay at scoring time "
            "(exact substring match). The exported worker bundle does not contain raw quote strings, quote "
            "counts or raw responses; although the sealed packet contains essay text locally, raw quote payloads "
            "are unavailable, so quote-instance denominators and semantic relevance/support cannot be reconstructed."
        ),
        "confidence_bins_reference": "[0,.2), [.2,.4), [.4,.6), [.6,.8), [.8,1.0]",
        "run1_primary": {},
        "all_runs": {},
        "qualitative_manual_review": {
            "status": "not_available",
            "manual_review_performed": False,
            "reason": (
                "The Kaggle session expired before the qualitative evidence-review sample could be exported. "
                "The transferred worker bundle contains validation flags, aggregate failure codes and scores, "
                "but raw responses, quotes, justifications and private T03 scoring stores were not exported. "
                "Although the sealed packet contains essay text locally, the scored outputs lack the quote and "
                "justification text required for the planned relevance/support review. No quotes, explanations "
                "or manual-review ratings were invented or reconstructed."
            ),
            "manual_review_rows_produced": 0,
            "planned_or_attempted_manual_labels": None,
        },
    }
    for c in CONDITIONS:
        rows1 = [table[k, c, 1] for k in ALL_RUN1[c]]
        y1, p1 = arrays(ALL_RUN1[c], (c, 1))
        ev1 = np.array([r["evidence_exact"] for r in rows1], dtype=bool)
        conf1 = np.array([r["confidence"] for r in rows1], dtype=float)
        ae1 = np.abs(p1 - y1)
        per_criterion = {}
        for j, t in enumerate(CRITERIA):
            per_criterion[t] = {
                "n_cells": int(len(rows1)),
                "exact_quote_valid_cells": int(ev1[:, j].sum()),
                "exact_quote_valid_rate": float(ev1[:, j].mean()),
            }
        record_count_dist = collections.Counter(ev1.sum(axis=1).tolist())
        exact_mask = ev1
        exact_quote_validation["run1_primary"][c] = {
            "scheduled_requests": sum(1 for k in keys if table[k, c, 1]),
            "eligible_records": len(rows1),
            "criterion_cells": int(ev1.size),
            "exact_quote_valid_cells": int(ev1.sum()),
            "criterion_level_exact_rate": float(ev1.mean()),
            "records_all_six_exact": int(ev1.all(axis=1).sum()),
            "records_all_six_exact_rate": float(ev1.all(axis=1).mean()),
            "records_any_exact": int(ev1.any(axis=1).sum()),
            "records_any_exact_rate": float(ev1.any(axis=1).mean()),
            "records_zero_exact": int((~ev1.any(axis=1)).sum()),
            "records_zero_exact_rate": float((~ev1.any(axis=1)).mean()),
            "criteria_exact_count_distribution": {str(k): int(v) for k, v in sorted(record_count_dist.items())},
            "per_criterion": per_criterion,
            "error_by_evidence_status": {
                "exact": {
                    "n_cells": int(exact_mask.sum()),
                    "mae": float(ae1[exact_mask].mean()) if exact_mask.any() else None,
                    "within_half_point": float(np.mean(ae1[exact_mask] <= 0.5)) if exact_mask.any() else None,
                    "exact_agreement": float(np.mean(ae1[exact_mask] == 0)) if exact_mask.any() else None,
                },
                "non_exact": {
                    "n_cells": int((~exact_mask).sum()),
                    "mae": float(ae1[~exact_mask].mean()) if (~exact_mask).any() else None,
                    "within_half_point": float(np.mean(ae1[~exact_mask] <= 0.5)) if (~exact_mask).any() else None,
                    "exact_agreement": float(np.mean(ae1[~exact_mask] == 0)) if (~exact_mask).any() else None,
                },
            },
            "schema_and_auxiliary_eligible_records": {
                "schema_compliant": int(sum(bool(r["schema_compliant"]) for r in rows1)),
                "schema_compliant_rate": float(np.mean([bool(r["schema_compliant"]) for r in rows1])),
                "auxiliary_valid_including_evidence": int(sum(bool(r["auxiliary_valid"]) for r in rows1)),
                "auxiliary_valid_rate": float(np.mean([bool(r["auxiliary_valid"]) for r in rows1])),
            },
        }
        rows_all = [
            table[k, c, r]
            for k in keys
            for r in (1, 2, 3)
            if (k, c, r) in table and table[k, c, r]["eligible"]
        ]
        ev_all = np.array([r["evidence_exact"] for r in rows_all], dtype=bool)
        exact_quote_validation["all_runs"][c] = {
            "eligible_records": len(rows_all),
            "criterion_cells": int(ev_all.size),
            "exact_quote_valid_cells": int(ev_all.sum()),
            "criterion_level_exact_rate": float(ev_all.mean()),
            "records_all_six_exact": int(ev_all.all(axis=1).sum()),
            "records_all_six_exact_rate": float(ev_all.all(axis=1).mean()),
            "records_any_exact": int(ev_all.any(axis=1).sum()),
            "records_zero_exact": int((~ev_all.any(axis=1)).sum()),
        }
        # Exact-quote rate by gold score level (aggregate across criteria).
        by_level = {}
        for s in SCORE_GRID:
            mask = y1 == s
            if mask.any():
                by_level[str(s)] = {
                    "n_criterion_cells": int(mask.sum()),
                    "exact_quote_valid_rate": float(ev1[mask].mean()),
                }
        exact_quote_validation["run1_primary"][c]["by_gold_score_level"] = by_level
        # Exact-quote validity by confidence bin (aggregate across criteria).
        by_conf = {}
        for lo, hi in ((0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0000001)):
            mask = (conf1 >= lo) & (conf1 < hi)
            label = f"[{lo:.1f},{min(hi, 1.0):.1f}{']' if hi > 1.0 else ')'}"
            by_conf[label] = {
                "n_criterion_cells": int(mask.sum()),
                "exact_quote_valid_rate": float(ev1[mask].mean()) if mask.any() else None,
                "mae": float(ae1[mask].mean()) if mask.any() else None,
                "within_half_point": float(np.mean(ae1[mask] <= 0.5)) if mask.any() else None,
            }
        exact_quote_validation["run1_primary"][c]["by_confidence_bin"] = by_conf

    # ---------------------------------------------- repeated-run consistency
    repeat_consistency = {
        "repeat_subset_n": len(repeat_keys),
        "repeat_total_runs": 3,
        "scheduled_repeat_requests": sum(1 for r in pred["rows"] if r["repeat"] > 1),
        "eligible_repeat_requests": sum(1 for r in pred["rows"] if r["repeat"] > 1 and r["eligible"]),
        "note": (
            "Repeated runs (run 2 and run 3 on the frozen 50-essay subset) assess determinism/consistency and "
            "are never merged into the run-1 confirmatory analysis. Registry values are referenced from the "
            "registered final_analysis.json; exact-vector checks are computed from sealed rows."
        ),
        "per_condition": {},
    }
    for c in CONDITIONS:
        per = {}
        for rep in (2, 3):
            ks = [
                k
                for k in repeat_keys
                if table[k, c, 1]["eligible"] and table[k, c, rep]["eligible"]
            ]
            y, p1, p2 = arrays(ks, (c, 1), (c, rep))
            per[f"run1_vs_run{rep}"] = {
                "n_pairs": len(ks),
                "identical_six_criterion_vectors": int(np.sum(np.all(p1 == p2, axis=1))),
                "identical_six_criterion_vector_rate": float(np.mean(np.all(p1 == p2, axis=1))) if ks else None,
                "max_absolute_score_difference": float(np.max(np.abs(p1 - p2))) if ks else None,
                "exact_cell_agreement": float(np.mean(p1 == p2)) if ks else None,
                "within_half_point": float(np.mean(np.abs(p1 - p2) <= 0.5)) if ks else None,
                "per_criterion": {
                    t: {
                        "qwk": _num(qwk(p1, p2)[j]),
                        "mae": float(mae(p1, p2)[j]),
                        "exact_agreement": float(np.mean(p1[:, j] == p2[:, j])),
                    }
                    for j, t in enumerate(CRITERIA)
                },
                "registered_final_analysis": final_analysis["repeat_consistency"][c].get(str(rep), {}),
            }
        triples = [
            k
            for k in repeat_keys
            if all(table[k, c, r]["eligible"] for r in (1, 2, 3))
        ]
        if triples:
            p1 = np.array([table[k, c, 1]["scores"] for k in sorted(triples)], float)
            p2 = np.array([table[k, c, 2]["scores"] for k in sorted(triples)], float)
            p3 = np.array([table[k, c, 3]["scores"] for k in sorted(triples)], float)
            all_identical = np.all(p1 == p2, axis=1) & np.all(p1 == p3, axis=1)
            per["complete_three_run_eligible"] = {
                "n_essays": len(triples),
                "all_three_identical_six_criterion_vectors": int(all_identical.sum()),
                "all_three_identical_rate": float(all_identical.mean()),
                "max_absolute_difference_across_three_runs": float(
                    max(np.max(np.abs(p1 - p2)), np.max(np.abs(p1 - p3)), np.max(np.abs(p2 - p3)))
                ),
            }
        else:
            per["complete_three_run_eligible"] = {"n_essays": 0}
        ineligible_by_run = {
            rep: {k for k in repeat_keys if not table[k, c, rep]["eligible"]}
            for rep in (1, 2, 3)
        }
        per["repeat_subset_eligibility"] = {
            "run1_eligible": sum(1 for k in repeat_keys if table[k, c, 1]["eligible"]),
            "run2_eligible": sum(1 for k in repeat_keys if table[k, c, 2]["eligible"]),
            "run3_eligible": sum(1 for k in repeat_keys if table[k, c, 3]["eligible"]),
            "repeat_essays_with_any_ineligible_run": sum(
                1 for k in repeat_keys if not all(table[k, c, r]["eligible"] for r in (1, 2, 3))
            ),
            "repeat_essays_ineligible_in_all_three_runs": len(
                ineligible_by_run[1] & ineligible_by_run[2] & ineligible_by_run[3]
            ),
            "repeat_essays_ineligible_in_run1_only": len(
                ineligible_by_run[1] - ineligible_by_run[2] - ineligible_by_run[3]
            ),
        }
        by_run_repeat_subset = {}
        for rep in (1, 2, 3):
            rows_rep = [table[k, c, rep] for k in sorted(repeat_keys)]
            by_run_repeat_subset[f"run{rep}"] = {
                "scheduled": len(rows_rep),
                "eligible": sum(bool(r["eligible"]) for r in rows_rep),
                "schema_compliant": sum(bool(r["schema_compliant"]) for r in rows_rep),
                "auxiliary_valid": sum(bool(r["auxiliary_valid"]) for r in rows_rep),
                "all_six_evidence_exact": sum(
                    bool(r["eligible"] and r["evidence_exact"] and all(r["evidence_exact"]))
                    for r in rows_rep
                ),
            }
        per["by_run_repeat_subset"] = by_run_repeat_subset
        repeat_consistency["per_condition"][c] = per

    # -------------------------------------------------- human reliability
    human_metrics = final_analysis.get("human_reference", {}).get("metrics", {})
    macro_undef = (
        human_metrics.get("macro_qwk_ci", {}).get("undefined")
        if human_metrics
        else None
    )
    macro_reps = (
        human_metrics.get("macro_qwk_ci", {}).get("replicates")
        if human_metrics
        else None
    )
    phrase_undef = (
        human_metrics.get("criteria", {}).get("Phraseology", {}).get("qwk_ci", {}).get("undefined")
        if human_metrics
        else None
    )
    phrase_reps = (
        human_metrics.get("criteria", {}).get("Phraseology", {}).get("qwk_ci", {}).get("replicates")
        if human_metrics
        else None
    )
    fallback_human_n = (
        len([r for r in human["rows"] if r["record_key"] in set(keys)]) if human is not None else 0
    )
    frozen_human_n = len(human["rows"]) if human is not None else 0
    human_limitations = [
        f"Only {fallback_human_n} of the 300 fallback essays ({frozen_human_n} of the frozen 500-essay packet) "
        "passed the strict linkage/cleanliness filter; the analyzed subset is tiny.",
        "Subset selection is highly restrictive (exact raw/final text correspondence, raw-average equality, no privacy flag), so it is not representative of all 300 fallback essays.",
        f"Bootstrap uncertainty is very wide; {macro_undef}/{macro_reps} macro-QWK bootstrap replicates were undefined and the macro QWK estimate is flagged unstable (>1% undefined), with Phraseology also unstable ({phrase_undef}/{phrase_reps} undefined).",
        "Human-human agreement is a contextual reliability reference, not a mathematical upper bound or a like-for-like model-vs-average comparison.",
        f"The remaining {frozen_human_n - fallback_human_n} verified linked rows belong to the unexecuted Colab 200-essay complement and are outside this fallback analysis.",
        "No human reliability result should be generalized to the full ELLIPSE test set or interpreted as a ceiling.",
    ]
    human_reliability = {
        "status": "validated_subset_computed" if human is not None else "not_available",
        "subset_definition": (
            "Strict T01 validated linkage: official test split, preliminary_clean, linked, exact raw/final text "
            "correspondence, no privacy flag, raw-rater arithmetic average agrees with all six released final "
            "criterion labels, valid on-grid individual analytic ratings, and exact arithmetic mean equals the "
            "released final label. This strict subset is distinct from the larger main_scoring analysis pool."
        ),
        "human_reference_verified_linkage": (
            bool(human.get("verified_linkage")) if human is not None else False
        ),
        "validated_linked_rows_in_frozen_500": len(human["rows"]) if human is not None else 0,
        "validated_linked_rows_in_fallback_300": fallback_human_n,
        "validated_linked_rows_in_unexecuted_colab_complement": (
            frozen_human_n - fallback_human_n
        ),
        "registered_metrics": final_analysis["human_reference"],
        "published_contextual_reference": {
            "source": "Crossley et al. pre-adjudication Cohen's kappa as extracted in docs/07/01",
            "values": PUBLISHED_KAPPA,
            "note": (
                "Published pre-adjudication Cohen's kappa values are contextual only; they are not quadratic "
                "weighted kappa, come from a different rating stage, and are not an accuracy ceiling."
            ),
        },
        "limitations": human_limitations,
    }
    if human is not None:
        fallback_keys_set = set(keys)
        hrows = [r for r in human["rows"] if r["record_key"] in fallback_keys_set]
        hr = np.array([r["rater1"] for r in hrows], dtype=float)
        hr2 = np.array([r["rater2"] for r in hrows], dtype=float)
        model_vs_rater = {}
        for c in CONDITIONS:
            valid_pairs = [
                (r, table[r["record_key"], c, 1])
                for r in hrows
                if table[r["record_key"], c, 1]["eligible"]
            ]
            if not valid_pairs:
                model_vs_rater[c] = {"n": 0}
                continue
            y_a = np.array([r["rater1"] for r, _ in valid_pairs], dtype=float)
            y_b = np.array([r["rater2"] for r, _ in valid_pairs], dtype=float)
            y_gold = np.array([gd[r["record_key"]]["scores"] for r, _ in valid_pairs], dtype=float)
            p_pred = np.array([row["scores"] for _, row in valid_pairs], dtype=float)
            model_vs_rater[c] = {
                "n": len(valid_pairs),
                "model_vs_individual_rater_a": {
                    "macro_qwk": _num(qwk(y_a, p_pred).mean()),
                    "macro_mae": float(mae(y_a, p_pred).mean()),
                },
                "model_vs_individual_rater_b": {
                    "macro_qwk": _num(qwk(y_b, p_pred).mean()),
                    "macro_mae": float(mae(y_b, p_pred).mean()),
                },
                "model_vs_final_average_check": {
                    "macro_qwk": _num(qwk(y_gold, p_pred).mean()),
                    "macro_mae": float(mae(y_gold, p_pred).mean()),
                },
            }
        human_reliability["contextual_model_vs_individual_rater_point_estimates"] = {
            "note": (
                "Descriptive point estimates on the same 9 validated fallback essays only; no intervals or "
                "hypothesis tests are reported for these tiny contextual comparisons."
            ),
            "by_condition": model_vs_rater,
        }

    # ------------------------------------------------------------- assemble
    result = {
        "status": "t07_extended_error_and_evidence_analysis",
        "scope": "test",
        "execution_scope": pred["execution_scope"],
        "operational_fallback_reason": fallback_reason,
        "methodology_note": (
            "Uses the unchanged registered final_analysis.json outputs for confirmatory contrasts and primary "
            "bootstrap intervals; extended diagnostics are descriptive/exploratory and do not alter frozen "
            "hypotheses, metrics, seeds or tests. No inference was rerun."
        ),
        "execution_summary": execution_summary,
        "hypotheses": hypotheses,
        "baseline_comparison": baseline_comparison,
        "error_by_criterion": error_by_criterion,
        "error_by_score_level": error_by_score_level,
        "error_by_essay": error_by_essay,
        "confidence_analysis": confidence_analysis,
        "exact_quote_validation": exact_quote_validation,
        "repeat_consistency": repeat_consistency,
        "human_reliability": human_reliability,
        "artifacts": {
            "registered_final_analysis_json": "results/experiment/final_analysis.json",
            "execution_report_json": "results/experiment/main_execution_report.json",
            "extended_analysis_json": "results/experiment/final_error_analysis.json",
            "summary_markdown": "results/experiment/T07_statistical_results_summary.md",
            "error_analysis_markdown": "results/experiment/T07_error_analysis.md",
            "hypothesis_conclusions_markdown": "results/experiment/T07_hypothesis_conclusions.md",
            "human_reliability_markdown": "results/experiment/T07_human_reliability.md",
            "verification_report_markdown": "results/experiment/T07_verification_report.md",
            "tables_dir": "results/experiment/tables",
            "figures_dir": "results/experiment/figures",
            "tables": [
                "t07_execution_summary.md",
                "t07_primary_contrasts.md",
                "t07_condition_metrics.md",
                "t07_baseline_comparison.md",
                "t07_error_by_criterion.md",
                "t07_error_by_score_level.md",
                "t07_error_by_essay.md",
                "t07_confidence_analysis.md",
                "t07_exact_quote_validation.md",
                "t07_repeat_consistency.md",
                "t07_human_reliability.md",
            ],
            "figures": [
                "t07_primary_contrasts.png",
                "t07_condition_metrics.png",
                "t07_confusion_matrices.png",
                "t07_error_level_and_magnitude.png",
                "t07_confidence_and_evidence.png",
                "t07_essay_error_distribution.png",
                "t07_repeat_consistency.png",
            ],
        },
    }
    emit_json(args.output, result)

    # ------------------------------------------------------------- tables
    args.tables_dir.mkdir(parents=True, exist_ok=True)
    args.figures_dir.mkdir(parents=True, exist_ok=True)

    # Execution table
    rows = []
    for c in CONDITIONS:
        b = final_analysis["conditions"][c]
        rows.append(
            [
                c,
                b["scheduled"],
                b["eligible"],
                f"{b['coverage']:.4f}",
                b["schema_compliant"],
                b["all_evidence_exact"],
                f"[{_fmt(b['fixed_denominator_mae_bounds'][0])}, {_fmt(b['fixed_denominator_mae_bounds'][1])}]",
            ]
        )
    exec_md = [
        "# T07 execution summary\n",
        f"**Scope:** sealed held-out test, predesignated 300-essay Kaggle fallback (`kaggle_fallback_300`).\n\n",
        f"**Operational fallback reason:** {fallback_reason}\n\n",
        "**Verified totals:** 300 unique essays; 1,200 scheduled requests; 1,192 score-eligible responses; "
        "296/300 complete three-condition essays (98.67% coverage); 50 repeated essays on the Kaggle workers.\n\n",
        "## Run-1 condition coverage\n\n",
        _md_table(
            ["Condition", "Scheduled", "Eligible", "Coverage", "Schema compliant", "All six criteria evidence-exact", "Fixed-denominator MAE bounds"],
            rows,
        ),
        "\n## Resource and reliability counters\n\n",
        _md_table(
            ["Metric", "Value"],
            [
                ["Completed workers", "Kaggle GPU workers 0 and 1 (planned workers 0/1/2; Colab worker 2 unavailable)"],
                ["Scheduled / eligible / complete", "1,200 / 1,192 / 296"],
                ["Regenerations", execution_summary["regenerations"]],
                ["Transport retries", execution_summary["transport_retries"]],
                ["Ineligible requests / unique essays", f"{execution_summary['ineligible_request_count']} / {execution_summary['ineligible_unique_essay_count']}"],
                ["Worker recorded-duration lower bounds (s)", ", ".join(f"{v:.1f}" for v in execution["worker_recorded_seconds_lower_bound"])],
                ["Max recorded duration (min, lower bound)", f"{execution_summary['timing']['max_recorded_minutes_lower_bound']:.1f}"],
                ["Usable requests/min (lower-bound timing)", f"{execution_summary['timing']['usable_requests_per_minute_estimate']:.3f}"],
            ],
        ),
        "\nTiming values are lower bounds excluding setup/model loading and may undercount partial wall time if a run was resumed.\n\n",
        "## Attempt, regeneration and failure outcomes\n\n",
        _md_table(
            ["Outcome", "Requests"],
            [
                ["Scheduled requests", execution_summary["scheduled_requests"]],
                ["Score-eligible requests", execution_summary["eligible_requests"]],
                ["First-attempt eligible requests", execution_summary["attempt_outcomes"]["first_attempt_eligible_requests"]],
                ["Regenerated requests", execution_summary["attempt_outcomes"]["regenerated_requests"]],
                ["Recovered after regeneration", execution_summary["attempt_outcomes"]["recovered_after_regeneration"]],
                ["Failed after regeneration", execution_summary["attempt_outcomes"]["failed_after_regeneration"]],
                ["Transport retries", execution_summary["transport_retries"]],
                ["Ineligible unique essays", execution_summary["ineligible_unique_essay_count"]],
            ],
        ),
        f"\nAll {execution_summary['ineligible_request_count']} ineligible rows are from "
        + (
            f"{list(c for c, n in execution_summary['ineligible_by_condition'].items() if n)[0].capitalize()} requests"
            if sum(1 for n in execution_summary["ineligible_by_condition"].values() if n) == 1
            else "conditions "
            + ", ".join(
                f"{c} ({n})"
                for c, n in execution_summary["ineligible_by_condition"].items()
                if n
            )
        )
        + " (by run: "
        + ", ".join(f"run {r}={n}" for r, n in execution_summary["ineligible_by_repeat"].items())
        + "). "
        + f"{execution_summary['ineligible_essays_all_three_runs']} essays failed in all three runs and "
        + f"{execution_summary['ineligible_essays_run1_only']} "
        + (
            "non-repeat essays failed in run 1 only. "
            if ineligible_essays_run1_only.isdisjoint(repeat_keys)
            else "essays failed in run 1 only. "
        )
        + f"{execution_summary['attempt_outcomes']['regenerated_requests']} requests were regenerated; "
        + f"{execution_summary['attempt_outcomes']['recovered_after_regeneration']} recovered and "
        + f"{execution_summary['attempt_outcomes']['failed_after_regeneration']} still failed after the one "
        + "allowed identical-prompt regeneration. "
        + f"{execution_summary['transport_retries']} transport retries occurred.\n\n",
        "### Failure-code event tallies\n\n",
        _md_table(
            ["Failure code", "All requests (attempt/criterion events)", "Ineligible responses only"],
            [
                [
                    code,
                    count,
                    execution_summary["ineligible_failure_code_events_across_attempts"].get(code, 0),
                ]
                for code, count in execution_summary["failure_code_events_all_requests_across_attempts"].items()
            ],
        ),
        "\nFailure-code tallies are attempt/criterion/quote events, not counts of unique requests; one request can "
        "carry multiple codes and one criterion can record more than one non-exact quote. `quote_not_exact` occurs mainly "
        f"as an auxiliary evidence flag on otherwise score-eligible responses ({execution_summary['ineligible_failure_code_events_across_attempts'].get('quote_not_exact', 0)} of "
        f"{execution_summary['failure_code_events_all_requests_across_attempts'].get('quote_not_exact', 0)} events are on the eight ineligible Names responses); auxiliary evidence failures do not "
        "invalidate scores or trigger regeneration.\n\n",
        _common_note(), "\n",
    ]
    emit_text(args.tables_dir / "t07_execution_summary.md", "".join(exec_md))

    # Primary contrasts table
    rows = []
    for label, h in hypotheses.items():
        rows.append(
            [
                label,
                h["contrast"],
                h["paired_n"],
                _fmt(h["delta_macro_qwk"]),
                _ci_fmt(h["delta_qwk_ci_nominal_95"]),
                _fmt(h["delta_macro_mae"]),
                _ci_fmt(h["delta_mae_ci_nominal_95"]),
                _fmt(h["p_one_sided"], 5),
                _fmt(h["holm_p"], 5),
                _fmt(h["hypothesis_supported"]),
            ]
        )
    per_crit_rows = []
    for label, h, contrast in (("H1", hypotheses["H1_descriptor_usefulness"], "full_vs_names"), ("H2", hypotheses["H2_semantic_alignment"], "full_vs_shuffled")):
        src = final_analysis["primary"][contrast]
        for t in CRITERIA:
            v = src["criteria"][t]
            per_crit_rows.append(
                [
                    label,
                    t,
                    _fmt(v["delta_qwk"]),
                    _ci_fmt(v["delta_qwk_ci"]),
                    _fmt(v["delta_mae"]),
                    _ci_fmt(v["delta_mae_ci"]),
                ]
            )
    contrast_md = [
        "# T07 primary hypothesis contrasts\n\n",
        "H1 and H2 are the two preregistered directional contrasts on run 1; ΔQWK > 0 favors Full. "
        "ΔMAE = MAE(comparator) − MAE(Full), so positive ΔMAE favors Full. The two one-sided permutation "
        "p-values use 10,000 paired vector-swap replicates and Holm adjustment across the two-hypothesis family. "
        "CIs are nominal 95% joint essay-bootstrap percentile intervals (10,000 replicates) and are not familywise-adjusted.\n\n",
        "## Macro hypotheses\n\n",
        _md_table(
            ["Hypothesis", "Contrast", "Paired n", "Δ macro QWK", "95% CI", "Δ macro MAE", "95% CI", "One-sided p", "Holm p", "Supported"],
            rows,
        ),
        "\n## Per-criterion paired contrasts (descriptive)\n\n",
        _md_table(["Hypothesis", "Criterion", "Δ QWK", "95% CI", "Δ MAE (comparator − full)", "95% CI"], per_crit_rows),
        "\n### Hypothesis conclusions\n\n",
        f"- **H1 (descriptor usefulness; Full vs Names):** {hypotheses['H1_descriptor_usefulness']['conclusion']} "
        f"Δ = {_fmt(hypotheses['H1_descriptor_usefulness']['delta_macro_qwk'])}, "
        f"95% CI {_ci_fmt(hypotheses['H1_descriptor_usefulness']['delta_qwk_ci_nominal_95'])}, "
        f"Holm p = {_fmt(hypotheses['H1_descriptor_usefulness']['holm_p'], 5)}.\n",
        f"- **H2 (semantic alignment; Full vs Shuffled):** {hypotheses['H2_semantic_alignment']['conclusion']} "
        f"Δ = {_fmt(hypotheses['H2_semantic_alignment']['delta_macro_qwk'])}, "
        f"95% CI {_ci_fmt(hypotheses['H2_semantic_alignment']['delta_qwk_ci_nominal_95'])}, "
        f"Holm p = {_fmt(hypotheses['H2_semantic_alignment']['holm_p'], 5)}.\n\n",
        _common_note(), "\n",
    ]
    emit_text(args.tables_dir / "t07_primary_contrasts.md", "".join(contrast_md))

    # Condition metrics table
    rows = []
    for c in CONDITIONS:
        m = final_analysis["conditions"][c]["metrics"]
        rows.append(
            [
                c,
                "Macro",
                m["n"],
                _fmt(m["macro_qwk"]),
                _ci_fmt(m["macro_qwk_ci"]),
                _fmt(m["macro_mae"]),
                _ci_fmt(m["macro_mae_ci"]),
                "—",
                "—",
                "—",
                "—",
            ]
        )
        for t in CRITERIA:
            v = m["criteria"][t]
            rows.append(
                [
                    c,
                    t,
                    m["n"],
                    _fmt(v["qwk"]),
                    _ci_fmt(v["qwk_ci"]),
                    _fmt(v["mae"]),
                    _ci_fmt(v["mae_ci"]),
                    _fmt(v["signed_error"]),
                    _fmt(v["rmse"]),
                    _fmt(v["within_half_point"]),
                    _fmt(v["exact_agreement"]),
                ]
            )
    cond_md = [
        "# T07 condition-level QWK and MAE results\n\n",
        "Per-criterion and macro estimates on run 1, sealed 300-essay fallback. Macro QWK is the arithmetic mean "
        "of the six criterion QWKs; macro MAE is the arithmetic mean of the six criterion MAEs. Intervals are "
        "nominal 95% percentile bootstrap intervals (10,000 joint essay-resampling replicates).\n\n",
        _md_table(
            ["Condition", "Scope", "n", "QWK", "QWK 95% CI", "MAE", "MAE 95% CI", "Signed error", "RMSE", "Within 0.5", "Exact"],
            rows,
        ),
        "\n", _common_note(), "\n",
    ]
    emit_text(args.tables_dir / "t07_condition_metrics.md", "".join(cond_md))

    # Baseline table
    b0 = final_analysis["mean_baseline_all"]
    rows = [
        ["Macro", b0["n"], _fmt(b0["macro_qwk"]), _ci_fmt(b0["macro_qwk_ci"]), _fmt(b0["macro_mae"]), _ci_fmt(b0["macro_mae_ci"])],
    ]
    for t in CRITERIA:
        v = b0["criteria"][t]
        rows.append([t, b0["n"], _fmt(v["qwk"]), _ci_fmt(v["qwk_ci"]), _fmt(v["mae"]), _ci_fmt(v["mae_ci"])])
    comp_rows = []
    for c in CONDITIONS:
        v = baseline_comparison["paired_bootstrap_condition_vs_baseline"][c]
        comp_rows.append(
            [
                c,
                _fmt(v["delta_macro_qwk"]),
                _ci_fmt(v["delta_qwk_ci"]),
                _fmt(v["delta_macro_mae_baseline_minus_condition"]),
                _ci_fmt(v["delta_mae_ci"]),
                bool(v["delta_macro_mae_baseline_minus_condition"] > 0),
            ]
        )
    baseline_md = [
        "# T07 mean baseline comparison\n\n",
        f"Mandatory simple baseline: per-criterion arithmetic mean of development labels (development n = {gold.get('baseline_development_n')}). "
        "The baseline is constant across essays within a criterion; QWK is approximately zero (chance-level) by construction when gold varies, "
        "while MAE can be lower than a systematically under-scoring model because predicted values sit near the dense middle of the label distribution.\n\n",
        "## Baseline metrics on the 300 fallback essays\n\n",
        _md_table(["Scope", "n", "QWK", "QWK 95% CI", "MAE", "MAE 95% CI"], rows),
        "\n## Paired condition vs baseline differences (descriptive)\n\n",
        _md_table(
            ["Condition", "Δ macro QWK (cond − baseline)", "95% CI", "Δ macro MAE (baseline − cond)", "95% CI", "Condition lower MAE than baseline?"],
            comp_rows,
        ),
        "\nPositive ΔMAE means the LLM condition has lower MAE than the mean baseline. "
        + (
            "All three LLM conditions have positive ΔQWK (discrimination above the constant baseline) "
            "but negative ΔMAE (higher absolute error than the constant mean baseline), driven by "
            "systematic under-scoring and compressed predicted score ranges.\n\n"
            if all(
                v["delta_macro_qwk"] > 0 and v["delta_macro_mae_baseline_minus_condition"] < 0
                for v in baseline_comparison["paired_bootstrap_condition_vs_baseline"].values()
            )
            else "Paired condition-vs-baseline differences are descriptive only; see the table above.\n\n"
        ),
        _common_note(), "\n",
    ]
    emit_text(args.tables_dir / "t07_baseline_comparison.md", "".join(baseline_md))

    # Error by criterion magnitude table
    crit_rows = []
    for c in CONDITIONS:
        for t in CRITERIA:
            v = error_by_criterion[c]["criteria"][t]
            mg = v["error_magnitude_counts"]
            crit_rows.append(
                [
                    c,
                    t,
                    v["n_cells"],
                    _fmt(v["mae"]),
                    _fmt(v["signed_error"]),
                    _fmt(v["rmse"]),
                    _fmt(v["within_half_point"]),
                    _fmt(v["exact_agreement"]),
                    f"{mg['0']}/{mg['0.5']}/{mg['1.0']}/{mg['1.5']}/{mg['>=2.0']}",
                    f"{_fmt(v['predicted_mean'], 3)} ± {_fmt(v['predicted_sd'], 3)}",
                    f"{_fmt(v['gold_mean'], 3)} ± {_fmt(v['gold_sd'], 3)}",
                ]
            )
    crit_md = [
        "# T07 error analysis by criterion and error magnitude\n\n",
        "Run-1 eligible criterion cells. Magnitude counts are counts of |prediction − gold| equal to "
        "0 / 0.5 / 1.0 / 1.5 / ≥2.0 score points out of eligible essays per condition and criterion. "
        "Mean ± SD and signed error summarize predicted-score spread and directional bias.\n\n",
        _md_table(
            ["Condition", "Criterion", "n", "MAE", "Signed error", "RMSE", "Within 0.5", "Exact", "Error magnitudes 0/0.5/1/1.5/≥2", "Predicted mean ± SD", "Gold mean ± SD"],
            crit_rows,
        ),
        "\n",
    ]
    emit_text(args.tables_dir / "t07_error_by_criterion.md", "".join(crit_md))

    # Error by score level
    lvl_rows = []
    for c in CONDITIONS:
        for s in SCORE_GRID:
            v = error_by_score_level["aggregate_across_criteria"][c][str(s)]
            if v.get("n_criterion_cells", 0) == 0:
                lvl_rows.append([c, f"{float(s):.1f}", 0, "—", "—", "—", "—", "—", "—", "—"])
            else:
                lvl_rows.append(
                    [
                        c,
                        f"{float(s):.1f}",
                        v["n_criterion_cells"],
                        _fmt(v["mae"]),
                        _fmt(v["signed_error"]),
                        _fmt(v["mean_predicted"]),
                        _fmt(v["exact_agreement"]),
                        _fmt(v["within_half_point"]),
                        _fmt(v["under_scored_rate"]),
                        _fmt(v["over_scored_rate"]),
                    ]
                )
    level_md = [
        "# T07 error analysis by gold score level\n\n",
        "Aggregated across the six criteria for descriptive display; original per-criterion gold-level tables remain "
        "in `final_analysis.json` under `error_by_criterion_gold_level` and in the private gold-linked analysis. "
        "All nine levels are retained. Levels 1.0 and 1.5 are sparse (4–5 criterion cells per condition) and unstable.\n\n",
        _md_table(
            ["Condition", "Gold level", "Criterion cells", "MAE", "Signed error", "Mean predicted", "Exact", "Within 0.5", "Under-scored rate", "Over-scored rate"],
            lvl_rows,
        ),
        "\nThe dominant pattern is strong regression toward the middle: "
        + (
            "gold levels 1.0–1.5 are over-scored in all conditions; "
            if all(
                error_by_score_level["aggregate_across_criteria"][c][s]["signed_error"] > 0
                for c in CONDITIONS
                for s in ("1.0", "1.5")
            )
            else "low gold levels show mixed signed errors; "
        )
        + "at gold 2.0 signed errors are "
        + ", ".join(
            f"{c} {_fmt(error_by_score_level['aggregate_across_criteria'][c]['2.0']['signed_error'], 3)}"
            for c in CONDITIONS
        )
        + "; "
        + (
            "gold levels ≥2.5 are under-scored in all conditions, "
            if all(
                error_by_score_level["aggregate_across_criteria"][c][str(s)]["signed_error"] < 0
                for c in CONDITIONS
                for s in SCORE_GRID
                if s >= 2.5
            )
            else "higher gold levels show mixed signed errors, "
        )
        + "with signed errors at gold level 5.0 of "
        + ", ".join(
            f"{c} {_fmt(error_by_score_level['aggregate_across_criteria'][c]['5.0']['signed_error'], 2)}"
            for c in CONDITIONS
        )
        + ".\n",
    ]
    emit_text(args.tables_dir / "t07_error_by_score_level.md", "".join(level_md))

    # Essay error table
    essay_rows = []
    for c in CONDITIONS:
        s = error_by_essay["per_condition"][c]
        em = s["essay_mean_absolute_error"]
        emx = s["essay_max_absolute_error"]
        th = s["essay_threshold_counts"]
        essay_rows.append(
            [
                c,
                s["n_essays"],
                _fmt(em["mean"]),
                _fmt(em["median"]),
                _fmt(em["q90"]),
                _fmt(em["max"]),
                _fmt(emx["mean"]),
                _fmt(emx["max"]),
                th["all_six_exact"],
                th["max_abs_error_ge_2_0"],
            ]
        )
    length_rows = []
    for c in CONDITIONS:
        for label, v in error_by_essay["length_bins"]["by_condition"][c].items():
            length_rows.append([c, label, v.get("n_essays", 0), _fmt(v.get("mean_words", 0), 1), _fmt(v.get("mae"))])
    prompt_rows = []
    for c in CONDITIONS:
        for label, v in error_by_essay["prompt_bins"]["by_condition"][c].items():
            prompt_rows.append([c, label, v["n_essays"], _fmt(v["mae"])])
    shift_rows = []
    for name, v in error_by_essay["condition_shifts_common_three_arm"].items():
        d = v["mean_absolute_criterion_shift_per_essay"]
        shift_rows.append(
            [
                name,
                _fmt(d["mean"]),
                _fmt(d["median"]),
                _fmt(d["q90"]),
                _fmt(d["max"]),
                f"{v['essays_with_identical_six_criterion_vectors']} ({_fmt(v['essays_with_identical_six_criterion_vectors_rate'])})",
            ]
        )
    lex_rows = []
    for c in CONDITIONS:
        v = error_by_essay["exploratory_text_features"]["by_condition"][c]
        lex_rows.append(
            [
                c,
                _fmt(v["spearman_essay_mean_abs_error_vs_length_words"], 3),
                _fmt(v["spearman_essay_mean_abs_error_vs_type_token_ratio"], 3),
            ]
        )
    essay_md = [
        "# T07 error analysis by essay\n\n",
        "All values are aggregates; no essay identifiers, record keys, essay text or per-essay score vectors are published. "
        "Essay-level errors are computed across the six criteria for each run-1 eligible essay.\n\n",
        "## Essay-level error distributions\n\n",
        _md_table(
            ["Condition", "n essays", "Essay mean MAE", "Median", "90th pct", "Max", "Mean of essay max error", "Max essay max error", "All six scores exact", "Essays with max error ≥2"],
            essay_rows,
        ),
        "\n## Essay error by development-derived length quartile bins\n\n",
        f"Development-derived whitespace-word quartiles: q25 = {q25}, q50 = {q50}, q75 = {q75}.\n\n",
        _md_table(["Condition", "Length bin", "n essays", "Mean words", "MAE"], length_rows),
        "\n## Essay error by prompt topic (topics with ≥10 fallback essays shown)\n\n",
        _md_table(["Condition", "Prompt topic", "n essays", "MAE"], prompt_rows),
        "\n## Condition score shifts on the 296-essay common complete set\n\n",
        _md_table(["Contrast", "Mean |shift| per essay", "Median", "90th pct", "Max", "Identical six-criterion vectors"], shift_rows),
        "\n## Exploratory text-feature associations\n\n",
        "Spearman correlations with essay mean absolute error (descriptive only; no confirmatory inference).\n\n",
        _md_table(["Condition", "Length (words)", "Type-token ratio"], lex_rows),
        "\n",
    ]
    emit_text(args.tables_dir / "t07_error_by_essay.md", "".join(essay_md))

    # Confidence table
    conf_rows = []
    for c in CONDITIONS:
        ca = confidence_analysis["bins"][c]
        for b in ca["bins"]:
            if b["n_cells"] == 0:
                continue
            conf_rows.append(
                [
                    c,
                    f"[{b['lower']:.1f}, {b['upper']:.1f}{']' if b['upper'] == 1.0 else ')'}",
                    b["n_cells"],
                    _fmt(b["fraction_cells"], 3),
                    _fmt(b["mean_confidence"], 3),
                    _fmt(b["mae"], 3),
                    _fmt(b["exact_agreement"], 3),
                    _fmt(b["within_half_point"], 3),
                    _fmt(b["calibration_gap_mean_confidence_minus_within_half_point"], 3),
                ]
            )
    conf_summary_rows = []
    for c in CONDITIONS:
        ca = confidence_analysis["bins"][c]
        conf_summary_rows.append(
            [
                c,
                ca["n_cells"],
                _fmt(ca["mean_confidence"], 3),
                f"{ca['confidence_min']:.2f}–{ca['confidence_max']:.2f}",
                ca["high_confidence_severe_error_cells"],
                ca["high_confidence_cells"],
                _fmt(ca["high_confidence_severe_error_rate_among_high_confidence"], 3),
                _fmt(ca["high_confidence_severe_error_fraction_all_cells"], 3),
                _fmt(ca["spearman_confidence_vs_abs_error"], 3),
                _fmt(ca["exploratory_ece_within_half_point"], 3),
            ]
        )
    conf_min = min(
        confidence_analysis["bins"][c]["confidence_min"] for c in CONDITIONS
    )
    conf_max = max(
        confidence_analysis["bins"][c]["confidence_max"] for c in CONDITIONS
    )
    names_conf_max = confidence_analysis["bins"]["names"]["confidence_max"]
    conf_md = [
        "# T07 confidence analysis\n\n",
        "Criterion-level self-reported confidence from run-1 eligible responses. Bins are fixed [0,.2), [.2,.4), "
        "[.4,.6), [.6,.8), [.8,1.0]. Within-half-point agreement is the operational calibration event; confidence is "
        "self-reported and is not a validated probability. Observed values ranged from "
        f"{conf_min:.2f} to {conf_max:.2f} (Names up to {names_conf_max:.2f}); "
        "bins with zero criterion cells in all conditions are omitted.\n\n",
        _md_table(
            ["Condition", "Confidence bin", "Cells", "Fraction", "Mean conf", "MAE", "Exact", "Within 0.5", "Gap (conf − within 0.5)"],
            conf_rows,
        ),
        "\n## High-confidence severe errors and correlation summary\n\n",
        _md_table(
            ["Condition", "Cells", "Mean conf", "Range", "High-conf severe errors", "High-conf cells", "Severe rate | high conf", "Overall cell fraction", "Spearman conf vs |error|", "Exploratory ECE"],
            conf_summary_rows,
        ),
        "\nHigh-confidence severe errors are confidence ≥0.8 with absolute error ≥2.0. Confidence is only weakly associated "
        "with absolute error and is negatively associated with predicted/gold scores in these data (see JSON); it should not "
        "be interpreted as calibrated certainty.\n",
    ]
    emit_text(args.tables_dir / "t07_confidence_analysis.md", "".join(conf_md))

    # Exact quote table
    quote_rows = []
    for c in CONDITIONS:
        q = exact_quote_validation["run1_primary"][c]
        quote_rows.append(
            [
                c,
                q["eligible_records"],
                q["criterion_cells"],
                q["exact_quote_valid_cells"],
                _fmt(q["criterion_level_exact_rate"]),
                q["records_all_six_exact"],
                _fmt(q["records_all_six_exact_rate"]),
                q["records_any_exact"],
                _fmt(q["records_any_exact_rate"]),
                q["records_zero_exact"],
            ]
        )
    quote_crit_rows = []
    for c in CONDITIONS:
        q = exact_quote_validation["run1_primary"][c]
        for t in CRITERIA:
            v = q["per_criterion"][t]
            quote_crit_rows.append([c, t, v["exact_quote_valid_cells"], v["n_cells"], _fmt(v["exact_quote_valid_rate"])])
    quote_err_rows = []
    for c in CONDITIONS:
        q = exact_quote_validation["run1_primary"][c]["error_by_evidence_status"]
        for status in ("exact", "non_exact"):
            v = q[status]
            quote_err_rows.append(
                [c, status, v["n_cells"], _fmt(v["mae"]), _fmt(v["within_half_point"]), _fmt(v["exact_agreement"])]
            )
    schema_rows = []
    for c in CONDITIONS:
        q = exact_quote_validation["run1_primary"][c]
        s = q["schema_and_auxiliary_eligible_records"]
        schema_rows.append(
            [
                c,
                q["eligible_records"],
                s["schema_compliant"],
                _fmt(s["schema_compliant_rate"]),
                s["auxiliary_valid_including_evidence"],
                _fmt(s["auxiliary_valid_rate"]),
                _fmt(q["criterion_level_exact_rate"]),
            ]
        )
    quote_level_rows = []
    for c in CONDITIONS:
        q = exact_quote_validation["run1_primary"][c]["by_gold_score_level"]
        for s in SCORE_GRID:
            v = q.get(str(s))
            if v:
                quote_level_rows.append(
                    [c, f"{float(s):.1f}", v["n_criterion_cells"], _fmt(v["exact_quote_valid_rate"])]
                )
    quote_conf_rows = []
    for c in CONDITIONS:
        q = exact_quote_validation["run1_primary"][c]["by_confidence_bin"]
        for label, v in q.items():
            if v["n_criterion_cells"]:
                quote_conf_rows.append(
                    [
                        c,
                        label,
                        v["n_criterion_cells"],
                        _fmt(v["exact_quote_valid_rate"]),
                        _fmt(v["mae"]),
                        _fmt(v["within_half_point"]),
                    ]
                )
    quote_md = [
        "# T07 exact-quote validation analysis\n\n",
        "Available statistic: per-criterion exact-quote validation flag (`evidence_exact`) recorded by the scorer "
        "for each eligible response; it is true only when the criterion's quotes were present/valid and every quote "
        "occurred verbatim in the essay. The exported worker bundle does not contain raw quotes, quote counts or "
        "raw responses; although the sealed packet contains essay text locally, raw quote payloads are unavailable, "
        "so quote-instance-level denominators cannot be reconstructed and semantic relevance/support were not "
        "manually reviewed.\n\n",
        "## Run-1 record and criterion-level validation\n\n",
        _md_table(
            ["Condition", "Eligible records", "Criterion cells", "Exact-valid cells", "Criterion exact rate", "Records all six exact", "All-six rate", "Records any exact", "Any rate", "Records zero exact"],
            quote_rows,
        ),
        "\n## Criterion-level exact quote rates (run 1)\n\n",
        _md_table(["Condition", "Criterion", "Exact-valid cells", "Eligible cells", "Rate"], quote_crit_rows),
        "\n## Error by exact-quote status (run 1)\n\n",
        _md_table(["Condition", "Evidence status", "Cells", "MAE", "Within 0.5", "Exact score"], quote_err_rows),
        "\nExact-match status was not consistently associated with lower score error ("
        + "; ".join(
            f"{c.capitalize()} exact "
            f"{_fmt(exact_quote_validation['run1_primary'][c]['error_by_evidence_status']['exact']['mae'], 3)} "
            f"vs non-exact "
            f"{_fmt(exact_quote_validation['run1_primary'][c]['error_by_evidence_status']['non_exact']['mae'], 3)}"
            for c in CONDITIONS
        )
        + "). Verbatim exactness is necessary for quote grounding but does not guarantee criterion relevance or "
        "score support.\n\n",
        "\n## Exact-quote validity by gold score level (run 1, aggregated across criteria)\n\n",
        _md_table(["Condition", "Gold level", "Criterion cells", "Exact-quote valid rate"], quote_level_rows),
        "\n## Exact-quote validity and error by confidence bin (run 1, aggregated across criteria)\n\n",
        _md_table(["Condition", "Confidence bin", "Criterion cells", "Exact-quote valid rate", "MAE", "Within 0.5"], quote_conf_rows),
        "\n## Schema, auxiliary and evidence compliance (run 1 eligible records)\n\n",
        _md_table(
            ["Condition", "Eligible records", "Schema compliant", "Schema rate", "Auxiliary valid incl. evidence", "Aux rate", "Criterion exact-quote rate"],
            schema_rows,
        ),
        "\n## Qualitative evidence review status\n\n",
        "**Not available.** The Kaggle session expired before the qualitative evidence-review sample could be exported. "
        "The transferred bundle contains validation flags and scores, but raw responses, quotes, justifications and private "
        "T03 scoring stores were not exported; the sealed packet's essay text alone cannot reconstruct the scored evidence "
        "sample because the generated quotes and justifications are unavailable. No manual relevance/support ratings, quotes "
        "or explanations were produced or invented. Exact-match rates are necessary for verbatim grounding but do not "
        "establish that a quote supports a score or is criterion-relevant.\n",
    ]
    emit_text(args.tables_dir / "t07_exact_quote_validation.md", "".join(quote_md))

    # Repeat table
    rep_rows = []
    for c in CONDITIONS:
        for key in ("run1_vs_run2", "run1_vs_run3"):
            v = repeat_consistency["per_condition"][c][key]
            rep_rows.append(
                [
                    c,
                    key.replace("run1_vs_", "run1 vs "),
                    v["n_pairs"],
                    v["identical_six_criterion_vectors"],
                    _fmt(v["identical_six_criterion_vector_rate"]),
                    _fmt(v["max_absolute_score_difference"]),
                    _fmt(v["exact_cell_agreement"]),
                    _fmt(v["within_half_point"]),
                ]
            )
    triple_rows = []
    for c in CONDITIONS:
        v = repeat_consistency["per_condition"][c]["complete_three_run_eligible"]
        e = repeat_consistency["per_condition"][c]["repeat_subset_eligibility"]
        triple_rows.append(
            [
                c,
                e["run1_eligible"],
                e["run2_eligible"],
                e["run3_eligible"],
                e["repeat_essays_with_any_ineligible_run"],
                v.get("n_essays", 0),
                v.get("all_three_identical_six_criterion_vectors", 0),
                _fmt(v.get("all_three_identical_rate")),
                _fmt(v.get("max_absolute_difference_across_three_runs")),
            ]
        )
    repeat_schema_rows = []
    for c in CONDITIONS:
        for rep in (1, 2, 3):
            v = repeat_consistency["per_condition"][c]["by_run_repeat_subset"][f"run{rep}"]
            repeat_schema_rows.append(
                [
                    c,
                    rep,
                    v["scheduled"],
                    v["eligible"],
                    v["schema_compliant"],
                    v["auxiliary_valid"],
                    v["all_six_evidence_exact"],
                ]
            )
    repeat_identical_pairs = [
        repeat_consistency["per_condition"][c][key]
        for c in CONDITIONS
        for key in ("run1_vs_run2", "run1_vs_run3")
    ]
    all_repeat_pairs_identical = all(
        v["n_pairs"] > 0 and v["identical_six_criterion_vectors"] == v["n_pairs"]
        for v in repeat_identical_pairs
    )
    repeat_attrition_parts = []
    for c in CONDITIONS:
        e = repeat_consistency["per_condition"][c]["repeat_subset_eligibility"]
        if e["repeat_essays_with_any_ineligible_run"] > 0:
            repeat_attrition_parts.append(
                f"{c} ({e['repeat_essays_ineligible_in_all_three_runs']} ineligible in all three runs; "
                f"{e['repeat_essays_ineligible_in_run1_only']} run-1 only)"
            )
    repeat_eligibility_text = (
        "All repeat-subset essays remained eligible in every run."
        if not repeat_attrition_parts
        else "Repeat-subset attrition: " + "; ".join(repeat_attrition_parts) + "."
    )
    repeat_md = [
        "# T07 repeated-run consistency\n\n",
        "Fifty repeated essays on the Kaggle workers were run twice more under the same frozen settings; repeated "
        "predictions are not merged into the run-1 confirmatory analysis. "
        + (
            "Among eligible repeat pairs, all score vectors are perfectly identical (per-criterion run-to-run "
            "QWK = 1.0, MAE = 0.0, exact agreement = 1.0, within-.5 = 1.0); per-run score SDs are therefore "
            "identical among eligible pairs. "
            if all_repeat_pairs_identical
            else "Eligible repeat pairs include score-vector changes; see the table below. "
        )
        + repeat_eligibility_text
        + "\n\n",
        _md_table(
            ["Condition", "Comparison", "Pairs", "Identical 6-score vectors", "Identical rate", "Max |Δ|", "Exact cells", "Within 0.5"],
            rep_rows,
        ),
        "\n## Repeat-subset eligibility and three-run identity\n\n",
        _md_table(
            ["Condition", "Run1 eligible", "Run2 eligible", "Run3 eligible", "Essays with any ineligible run", "Triple-eligible n", "All three identical", "Identical rate", "Max |Δ| across runs"],
            triple_rows,
        ),
        "\n## Repeat-subset schema and evidence compliance by run\n\n",
        _md_table(
            ["Condition", "Run", "Scheduled", "Eligible", "Schema compliant", "Auxiliary valid", "All six criteria evidence-exact"],
            repeat_schema_rows,
        ),
        "\nPer-criterion run-to-run metrics and bootstrap intervals are in `final_analysis.json` under `repeat_consistency`; "
        "they are all QWK = 1.0 and MAE = 0.0 for every criterion and condition among eligible pairs.\n",
    ]
    emit_text(args.tables_dir / "t07_repeat_consistency.md", "".join(repeat_md))

    # Human reliability table
    hm = final_analysis["human_reference"]
    if hm.get("status") == "validated_subset":
        m = hm["metrics"]
        hrows = [
            ["Macro", m["n"], _fmt(m["macro_qwk"]), _ci_fmt(m["macro_qwk_ci"]), _fmt(m["macro_mae"]), _ci_fmt(m["macro_mae_ci"])],
        ]
        for t in CRITERIA:
            v = m["criteria"][t]
            hrows.append([t, m["n"], _fmt(v["qwk"]), _ci_fmt(v["qwk_ci"]), _fmt(v["mae"]), _ci_fmt(v["mae_ci"])])
    else:
        hrows = [["Not available", 0, "—", "—", "—", "—"]]
    krows = [[t, f"{v:.3f}"] for t, v in PUBLISHED_KAPPA.items()]
    model_rater_rows = []
    if "contextual_model_vs_individual_rater_point_estimates" in human_reliability:
        for c in CONDITIONS:
            v = human_reliability["contextual_model_vs_individual_rater_point_estimates"]["by_condition"][c]
            if v.get("n", 0) == 0:
                model_rater_rows.append([c, 0, "—", "—", "—", "—", "—", "—"])
            else:
                model_rater_rows.append(
                    [
                        c,
                        v["n"],
                        _fmt(v["model_vs_individual_rater_a"]["macro_qwk"]),
                        _fmt(v["model_vs_individual_rater_a"]["macro_mae"]),
                        _fmt(v["model_vs_individual_rater_b"]["macro_qwk"]),
                        _fmt(v["model_vs_individual_rater_b"]["macro_mae"]),
                        _fmt(v["model_vs_final_average_check"]["macro_qwk"]),
                        _fmt(v["model_vs_final_average_check"]["macro_mae"]),
                    ]
                )
    human_md = [
        "# T07 human inter-rater reliability on verified linked subset\n\n",
        f"**Analyzed subset size:** n = {human_reliability['validated_linked_rows_in_fallback_300']} of the 300 fallback essays "
        f"({human_reliability['validated_linked_rows_in_frozen_500']} of the frozen 500-essay packet). "
        "The subset is the strict T01 validated-linkage/clean set and is much smaller than the 300-essay analysis sample. "
        "Human-human metrics use the two individual raters on the same verified subset; they are contextual reliability "
        "references, not a mathematical ceiling or a like-for-like model-average comparison.\n\n",
        "## Human-human QWK and MAE (verified subset)\n\n",
        _md_table(["Scope", "n", "QWK", "QWK 95% CI", "MAE", "MAE 95% CI"], hrows),
        f"\n**Instability:** {macro_undef}/{macro_reps} macro-QWK bootstrap replicates were undefined and the macro QWK interval is flagged "
        f"unstable by the preregistered >1% rule; Phraseology also exceeded the threshold ({phrase_undef}/{phrase_reps} undefined). "
        "Per-criterion intervals are very wide because n is tiny.\n\n",
        "## Contextual model vs individual rater point estimates (same subset, descriptive only)\n\n",
        _md_table(
            ["Condition", "n", "vs rater A QWK", "vs rater A MAE", "vs rater B QWK", "vs rater B MAE", "vs final average QWK", "vs final average MAE"],
            model_rater_rows,
        ),
        "\n## Published contextual reference (not comparable QWK)\n\n",
        _md_table(["Criterion", "Published pre-adjudication Cohen's kappa"], krows),
        "\nPublished values are from Crossley et al. as extracted in the literature review; they are pre-adjudication "
        "Cohen's kappa from a different rating stage, not quadratic weighted kappa and not an accuracy ceiling.\n\n",
        "## Limitations\n\n",
        *[f"- {x}\n" for x in human_reliability["limitations"]],
        "\n",
    ]
    emit_text(args.tables_dir / "t07_human_reliability.md", "".join(human_md))

    # ------------------------------------------------------------- figures
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    # Figure 1: primary contrast forest plots.
    labels = ["Macro"] + list(CRITERIA)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, (hlabel, contrast, src) in zip(
        axes,
        (
            ("H1: Full vs Names", "full_vs_names", final_analysis["primary"]["full_vs_names"]),
            ("H2: Full vs Shuffled", "full_vs_shuffled", final_analysis["primary"]["full_vs_shuffled"]),
        ),
    ):
        vals = [src["delta_macro_qwk"]] + [src["criteria"][t]["delta_qwk"] for t in CRITERIA]
        cis = [src["delta_qwk_ci"]] + [src["criteria"][t]["delta_qwk_ci"] for t in CRITERIA]
        ypos = np.arange(len(labels))[::-1]
        xerr = np.array([[v - c["lower"] for v, c in zip(vals, cis)], [c["upper"] - v for v, c in zip(vals, cis)]])
        ax.errorbar(vals, ypos, xerr=xerr, fmt="o", color=COLORS["full"], ecolor="#333333", elinewidth=1.1, capsize=3, ms=5)
        ax.axvline(0.0, color="#222222", lw=0.9)
        ax.axvline(0.05, color="#888888", lw=0.8, ls="--")
        ax.axvline(-0.05, color="#888888", lw=0.8, ls="--")
        ax.set_yticks(ypos)
        ax.set_yticklabels(labels if ax is axes[0] else labels)
        ax.set_xlabel("Δ QWK (Full − comparator)")
        ax.set_title(f"{hlabel}\nHolm p = {_fmt(src['holm_p'], 5)}", loc="left")
        ax.grid(axis="x", color="#dddddd", lw=0.5)
        for v, yp in zip(vals, ypos):
            ax.annotate(f"{v:+.3f}", (v, yp), xytext=(4, 6), textcoords="offset points", fontsize=7, color="#333333")
    axes[0].set_xlim(-0.16, 0.23)
    fig.suptitle("T07 preregistered paired QWK contrasts (300-essay Kaggle fallback; 95% bootstrap CIs)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(args.figures_dir / "t07_primary_contrasts.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 2: condition metrics with CIs.
    x = np.arange(len(labels))
    width = 0.25
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for ax, metric, title in (
        (axes[0], "qwk", "Quadratic weighted kappa (QWK)"),
        (axes[1], "mae", "Mean absolute error (MAE)"),
    ):
        for offset, c in zip((-width, 0, width), CONDITIONS):
            m = final_analysis["conditions"][c]["metrics"]
            if metric == "qwk":
                vals = [m["macro_qwk"]] + [m["criteria"][t]["qwk"] for t in CRITERIA]
                cis = [m["macro_qwk_ci"]] + [m["criteria"][t]["qwk_ci"] for t in CRITERIA]
            else:
                vals = [m["macro_mae"]] + [m["criteria"][t]["mae"] for t in CRITERIA]
                cis = [m["macro_mae_ci"]] + [m["criteria"][t]["mae_ci"] for t in CRITERIA]
            lower = [v - ci["lower"] for v, ci in zip(vals, cis)]
            upper = [ci["upper"] - v for v, ci in zip(vals, cis)]
            ax.bar(x + offset, vals, width=width, color=COLORS[c], label=c, alpha=0.9)
            ax.errorbar(x + offset, vals, yerr=[lower, upper], fmt="none", ecolor="#222222", elinewidth=0.8, capsize=2)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=25, ha="right")
        ax.set_title(title, loc="left")
        ax.grid(axis="y", color="#dddddd", lw=0.5)
        if metric == "qwk":
            ax.set_ylim(0, None)
        else:
            b0 = final_analysis["mean_baseline_all"]
            for i, val in enumerate([b0["macro_mae"]] + [b0["criteria"][t]["mae"] for t in CRITERIA]):
                ax.scatter(i, val, marker="D", s=22, color=COLORS["baseline"], zorder=5, label="mean baseline" if i == 0 else None)
    axes[0].legend(ncol=4, loc="upper right")
    axes[1].legend(ncol=4, loc="upper right")
    fig.suptitle("T07 condition QWK and MAE with 95% bootstrap CIs (run 1)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(args.figures_dir / "t07_condition_metrics.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 3: per-criterion confusion matrices (row-normalized by gold).
    fig, axes = plt.subplots(3, 6, figsize=(19, 9), sharex=True, sharey=True)
    im = None
    level_labels = [str(v).rstrip("0").rstrip(".") for v in SCORE_GRID]
    for row_idx, c in enumerate(CONDITIONS):
        m = final_analysis["conditions"][c]["metrics"]
        for col_idx, t in enumerate(CRITERIA):
            ax = axes[row_idx, col_idx]
            cm = np.array(m["criteria"][t]["confusion_matrix"], dtype=float)
            row_sums = cm.sum(axis=1, keepdims=True)
            norm = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums > 0)
            im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1, origin="lower", aspect="auto")
            if row_idx == 0:
                ax.set_title(t, fontsize=9)
            if col_idx == 0:
                ax.set_ylabel(f"{c}\nGold")
            if row_idx == 2:
                ax.set_xlabel("Predicted")
            ax.set_xticks(np.arange(0, 9, 2))
            ax.set_xticklabels(level_labels[::2], fontsize=6, rotation=0)
            ax.set_yticks(np.arange(0, 9, 2))
            ax.set_yticklabels(level_labels[::2], fontsize=6)
    fig.suptitle("T07 per-criterion confusion matrices by condition (row-normalized by gold score; run 1)", fontsize=12)
    fig.subplots_adjust(top=0.9, right=0.9, hspace=0.25, wspace=0.18)
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.02, pad=0.02)
    cbar.set_label("P(predicted | gold)")
    fig.savefig(args.figures_dir / "t07_confusion_matrices.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 4: error by gold level and error magnitude distribution.
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    ax = axes[0]
    for c in CONDITIONS:
        lv = error_by_score_level["aggregate_across_criteria"][c]
        xs = [float(s) for s in SCORE_GRID if lv[str(s)].get("n_criterion_cells", 0) > 0]
        ys = [lv[str(s)]["mae"] for s in SCORE_GRID if lv[str(s)].get("n_criterion_cells", 0) > 0]
        ns = [lv[str(s)]["n_criterion_cells"] for s in SCORE_GRID if lv[str(s)].get("n_criterion_cells", 0) > 0]
        ax.plot(xs, ys, marker="o", lw=1.5, color=COLORS[c], label=c)
    ax.set_xlabel("Gold score level")
    ax.set_ylabel("Mean absolute error (across criteria)")
    ax.set_title("(a) Error rises sharply at higher gold levels", loc="left")
    ax.set_xticks(SCORE_GRID)
    ax.grid(color="#dddddd", lw=0.5)
    ax.legend(title="Condition")
    ax = axes[1]
    mag_labels = ["0", "0.5", "1.0", "1.5", ">=2.0"]
    mag_x = np.arange(len(mag_labels))
    width = 0.25
    for offset, c in zip((-width, 0, width), CONDITIONS):
        counts = np.zeros(5)
        total = 0
        for t in CRITERIA:
            mg = error_by_criterion[c]["criteria"][t]["error_magnitude_counts"]
            counts += np.array([mg["0"], mg["0.5"], mg["1.0"], mg["1.5"], mg[">=2.0"]], float)
            total += error_by_criterion[c]["criteria"][t]["n_cells"]
        ax.bar(mag_x + offset, counts / total, width=width, color=COLORS[c], label=c, alpha=0.9)
    ax.set_xticks(mag_x)
    ax.set_xticklabels(mag_labels)
    ax.set_xlabel("Absolute error magnitude (score points)")
    ax.set_ylabel("Fraction of run-1 criterion cells")
    ax.set_title("(b) Error magnitude distribution", loc="left")
    ax.grid(axis="y", color="#dddddd", lw=0.5)
    fig.suptitle("T07 quantitative error analysis by gold score level and error magnitude", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(args.figures_dir / "t07_error_level_and_magnitude.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 5: confidence diagnostic and exact-quote validation.
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    ax = axes[0]
    for c in CONDITIONS:
        ca = confidence_analysis["bins"][c]
        xs, ys = [], []
        for b in ca["bins"]:
            if b["n_cells"] > 0:
                xs.append(b["mean_confidence"])
                ys.append(b["within_half_point"])
        ax.plot(xs, ys, marker="o", lw=1.5, color=COLORS[c], label=c)
    ax.plot([0.6, 1.0], [0.6, 1.0], ls="--", color="#777777", lw=1, label="perfect calibration")
    ax.set_xlim(0.6, 1.0)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("Mean self-reported confidence in bin")
    ax.set_ylabel("Observed P(|error| ≤ 0.5)")
    ax.set_title("(a) Confidence vs within-half-point coverage", loc="left")
    ax.grid(color="#dddddd", lw=0.5)
    ax.legend()
    ax = axes[1]
    x = np.arange(len(CRITERIA))
    width = 0.25
    for offset, c in zip((-width, 0, width), CONDITIONS):
        q = exact_quote_validation["run1_primary"][c]["per_criterion"]
        vals = [q[t]["exact_quote_valid_rate"] for t in CRITERIA]
        ax.bar(x + offset, vals, width=width, color=COLORS[c], label=c, alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(CRITERIA, rotation=25, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Criterion exact-quote valid rate")
    ax.set_title("(b) Exact-quote validation by criterion (run 1)", loc="left")
    ax.grid(axis="y", color="#dddddd", lw=0.5)
    ax.legend()
    fig.suptitle("T07 confidence and exact-quote validation diagnostics", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(args.figures_dir / "t07_confidence_and_evidence.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 6: essay-level error distribution and length bins.
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    ax = axes[0]
    essay_arrays = []
    for c in CONDITIONS:
        ks = ALL_RUN1[c]
        y, pc = arrays(ks, (c, 1))
        essay_arrays.append(np.abs(pc - y).mean(axis=1))
    boxes = ax.boxplot(
        essay_arrays,
        tick_labels=list(CONDITIONS),
        patch_artist=True,
        widths=0.55,
        boxprops={"edgecolor": "#333333"},
        medianprops={"color": "#222222"},
        whiskerprops={"color": "#333333"},
        capprops={"color": "#333333"},
    )
    for patch, c in zip(boxes["boxes"], CONDITIONS):
        patch.set_facecolor(COLORS[c])
        patch.set_alpha(0.3)
    for i, (c, vals) in enumerate(zip(CONDITIONS, essay_arrays), start=1):
        jitter = np.linspace(-0.08, 0.08, len(vals))
        ax.scatter(np.full(len(vals), i) + jitter, vals, s=3, alpha=0.25, color=COLORS[c])
    ax.set_ylabel("Per-essay mean absolute error (six criteria)")
    ax.set_title("(a) Essay-level mean absolute error distribution", loc="left")
    ax.grid(axis="y", color="#dddddd", lw=0.5)
    ax = axes[1]
    bin_labels = ["<=q25", "(q25,q50]", "(q50,q75]", ">q75"]
    bin_x = np.arange(len(bin_labels))
    width = 0.25
    for offset, c in zip((-width, 0, width), CONDITIONS):
        vals = []
        ns = []
        for label in bin_labels:
            b = error_by_essay["length_bins"]["by_condition"][c][label]
            vals.append(b.get("mae", 0) if b.get("n_essays", 0) else 0)
            ns.append(b.get("n_essays", 0))
        ax.bar(bin_x + offset, vals, width=width, color=COLORS[c], label=c, alpha=0.9)
        for x_, v, n_ in zip(bin_x + offset, vals, ns):
            if n_:
                ax.annotate(str(n_), (x_, v), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=6)
    ax.set_xticks(bin_x)
    ax.set_xticklabels(bin_labels)
    ax.set_xlabel("Development-derived essay length quartile (words)")
    ax.set_ylabel("Mean absolute error")
    ax.set_title("(b) MAE by essay length bin (n above bars)", loc="left")
    ax.grid(axis="y", color="#dddddd", lw=0.5)
    ax.legend()
    fig.suptitle("T07 essay-level quantitative error analysis", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(args.figures_dir / "t07_essay_error_distribution.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 7: repeated-run consistency summary.
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    ax = axes[0]
    x = np.arange(len(CRITERIA))
    width = 0.25
    for offset, c in zip((-width, 0, width), CONDITIONS):
        v = repeat_consistency["per_condition"][c]["run1_vs_run2"]["per_criterion"]
        ax.bar(x + offset, [v[t]["exact_agreement"] for t in CRITERIA], width=width, color=COLORS[c], label=c, alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(CRITERIA, rotation=25, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Exact cell agreement (run 1 vs run 2)")
    ax.set_title("(a) Per-criterion repeat agreement", loc="left")
    ax.grid(axis="y", color="#dddddd", lw=0.5)
    ax.legend()
    ax = axes[1]
    for offset, c in zip((-width, 0, width), CONDITIONS):
        e = repeat_consistency["per_condition"][c]["repeat_subset_eligibility"]
        vals = [e["run1_eligible"], e["run2_eligible"], e["run3_eligible"]]
        ax.bar(np.arange(3) + offset, vals, width=width, color=COLORS[c], label=c, alpha=0.9)
    ax.set_xticks(np.arange(3))
    ax.set_xticklabels(["Run 1", "Run 2", "Run 3"])
    ax.set_ylim(0, 55)
    ax.set_ylabel("Eligible essays among 50 repeat essays")
    ax.set_title("(b) Repeat-subset eligibility by run", loc="left")
    ax.grid(axis="y", color="#dddddd", lw=0.5)
    ax.legend()
    fig.suptitle("T07 repeated-run consistency (50 frozen repeat essays; repeated runs not merged)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(args.figures_dir / "t07_repeat_consistency.png", bbox_inches="tight")
    plt.close(fig)

    print(
        json.dumps(
            {
                "status": "ok",
                "output": str(args.output),
                "sample_n": len(keys),
                "complete_three_arm_n": len(COMMON),
                "hypotheses": {k: v["conclusion"] for k, v in hypotheses.items()},
                "human_subset_n": human_reliability["validated_linked_rows_in_fallback_300"],
                "figures_written": 7,
                "tables_written": 11,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
