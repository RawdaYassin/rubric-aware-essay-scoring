"""Descriptive exploratory data analysis for ELLIPSE development/test splits.

Development data are used for methodological planning. Held-out test analysis
is restricted to descriptive distribution comparison, data-quality checks and
prospective sampling preparation. No model, prompt or threshold optimization
uses held-out data.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from aes.data.loader import EllipseDataset
from aes.data.privacy import write_public_json, write_public_text
from aes.data.quality import (
    essay_length_summary,
    missingness_records,
    prompt_distribution,
    score_distributions,
)
from aes.data.schema import (
    CRITERIA,
    LABEL_COLUMNS,
    OVERALL_COLUMN,
    PROFICIENCY_STRATA,
    SCORE_GRID,
    TEXT_COLUMN,
    proficiency_stratum,
)
from aes.serialization import to_jsonable


def _pearson_matrix(values: np.ndarray) -> np.ndarray:
    """Pearson correlation matrix without requiring scipy."""
    with np.errstate(divide="ignore", invalid="ignore"):
        matrix = np.corrcoef(values, rowvar=False)
    return matrix


def _spearman_matrix(frame: pd.DataFrame) -> np.ndarray:
    """Spearman matrix via average ranks + Pearson correlation (no scipy)."""
    ranks = frame.rank(method="average").to_numpy(dtype=float)
    return _pearson_matrix(ranks)


def _spearman_pair(left: pd.Series, right: pd.Series) -> float:
    values = np.column_stack(
        [
            left.rank(method="average").to_numpy(dtype=float),
            right.rank(method="average").to_numpy(dtype=float),
        ]
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = np.corrcoef(values, rowvar=False)
    return float(corr[0, 1])


def _correlation_matrix(frame: pd.DataFrame, method: str) -> dict[str, Any]:
    selected = frame.loc[:, list(CRITERIA)]
    if method == "spearman":
        matrix_array = _spearman_matrix(selected)
    elif method == "pearson":
        matrix_array = _pearson_matrix(selected.to_numpy(dtype=float))
    else:  # pragma: no cover - internal guard
        raise ValueError(f"Unsupported correlation method: {method}")
    return {
        "method": method,
        "criteria_order": list(CRITERIA),
        "matrix": [
            [None if pd.isna(value) else round(float(value), 6) for value in row]
            for row in matrix_array
        ],
    }


def criterion_correlations(frame: pd.DataFrame) -> dict[str, Any]:
    """Human analytic-criterion correlation matrices (development decisions)."""
    return {
        "spearman": _correlation_matrix(frame, "spearman"),
        "pearson": _correlation_matrix(frame, "pearson"),
        "overall_vs_criteria_spearman": {
            criterion: round(
                _spearman_pair(frame[OVERALL_COLUMN], frame[criterion]), 6
            )
            for criterion in CRITERIA
        },
    }


def dev_test_comparison(development: pd.DataFrame, test: pd.DataFrame) -> dict[str, Any]:
    """Descriptive comparison only; no model/feature selection is performed."""
    columns = list(LABEL_COLUMNS)
    per_column = []
    for column in columns:
        dev_dist = score_distributions(development)[column]
        test_dist = score_distributions(test)[column]
        dev_probs = np.array(list(dev_dist["proportions"].values()), dtype=float)
        test_probs = np.array(list(test_dist["proportions"].values()), dtype=float)
        per_column.append(
            {
                "column": column,
                "development_mean": dev_dist["mean"],
                "test_mean": test_dist["mean"],
                "mean_difference_test_minus_dev": round(test_dist["mean"] - dev_dist["mean"], 4),
                "development_std": dev_dist["std"],
                "test_std": test_dist["std"],
                "total_variation_distance": round(
                    float(0.5 * np.abs(dev_probs - test_probs).sum()), 6
                ),
                "max_abs_level_proportion_difference": round(
                    float(np.abs(dev_probs - test_probs).max()), 6
                ),
            }
        )

    dev_chars = development[TEXT_COLUMN].str.len().to_numpy(dtype=float)
    test_chars = test[TEXT_COLUMN].str.len().to_numpy(dtype=float)
    dev_prompts = set(development["prompt"])
    test_prompts = set(test["prompt"])
    shared_prompts = sorted(dev_prompts.intersection(test_prompts))
    dev_prompt_counts = development["prompt"].value_counts().to_dict()
    test_prompt_counts = test["prompt"].value_counts().to_dict()
    prompt_count_diffs = [
        int(test_prompt_counts.get(prompt, 0) - dev_prompt_counts.get(prompt, 0))
        for prompt in shared_prompts
    ]
    return {
        "purpose": (
            "Descriptive distribution comparison and integrity check only; "
            "not used for model, prompt, hyperparameter or threshold tuning."
        ),
        "labels": per_column,
        "essay_char_length": {
            "development": {
                "mean": round(float(dev_chars.mean()), 4),
                "std": round(float(dev_chars.std(ddof=0)), 4),
                "median": round(float(np.median(dev_chars)), 4),
            },
            "test": {
                "mean": round(float(test_chars.mean()), 4),
                "std": round(float(test_chars.std(ddof=0)), 4),
                "median": round(float(np.median(test_chars)), 4),
            },
            "mean_difference_test_minus_dev": round(
                float(test_chars.mean() - dev_chars.mean()), 4
            ),
        },
        "prompts": {
            "development_unique": len(dev_prompts),
            "test_unique": len(test_prompts),
            "shared_prompt_count": len(shared_prompts),
            "development_only_count": len(dev_prompts - test_prompts),
            "test_only_count": len(test_prompts - dev_prompts),
            "shared_prompt_essay_count_difference": {
                "min": min(prompt_count_diffs, default=0),
                "max": max(prompt_count_diffs, default=0),
                "mean": (
                    round(float(np.mean(prompt_count_diffs)), 4) if prompt_count_diffs else 0.0
                ),
            },
        },
    }


def proficiency_level_distribution(frame: pd.DataFrame) -> dict[str, Any]:
    total = len(frame)
    overall_counts = {
        f"{value:.1f}": int((frame[OVERALL_COLUMN] == value).sum()) for value in SCORE_GRID
    }
    strata = pd.Series(
        [proficiency_stratum(value) for value in frame[OVERALL_COLUMN].tolist()],
        name="stratum",
    )
    strata_counts = strata.value_counts().to_dict()
    return {
        "overall_counts": overall_counts,
        "overall_proportions": {
            key: round(value / total, 6) if total else 0.0
            for key, value in overall_counts.items()
        },
        "preliminary_proficiency_strata": {
            label: {
                "range": [low, high],
                "count": int(strata_counts.get(label, 0)),
                "proportion": round(strata_counts.get(label, 0) / total, 6) if total else 0.0,
            }
            for label, low, high in PROFICIENCY_STRATA
        },
    }


def compute_eda(dataset: EllipseDataset) -> dict[str, Any]:
    """Compute all public EDA tables from validated development/test splits."""
    dev = dataset.development
    test = dataset.test

    score_tables = {
        "development": score_distributions(dev),
        "test": score_distributions(test),
    }
    length_tables = {
        "development": essay_length_summary(dev),
        "test": essay_length_summary(test),
    }
    prompt_tables = {
        "development": prompt_distribution(dev),
        "test": prompt_distribution(test),
    }
    missingness = {
        "development": missingness_records(dev),
        "test": missingness_records(test),
    }
    proficiency = {
        "development": proficiency_level_distribution(dev),
        "test": proficiency_level_distribution(test),
    }
    correlations = criterion_correlations(dev)
    comparison = dev_test_comparison(dev, test)

    tables = {
        "score_distributions": score_tables,
        "score_level_frequencies": score_tables,
        "dev_test_comparison": comparison,
        "essay_lengths": length_tables,
        "prompt_frequencies": prompt_tables,
        "human_criterion_correlations": correlations,
        "criterion_correlations": correlations,
        "missingness_summary": missingness,
        "holistic_proficiency_levels": proficiency,
    }
    summary: dict[str, Any] = {
        "eda_version": 1,
        "split_sizes": {"development": int(len(dev)), "test": int(len(test))},
        "criteria_order": list(CRITERIA),
        "score_grid": list(SCORE_GRID),
        "decision_data_policy": (
            "Development data are the sole basis for methodological decisions. "
            "Test tables are descriptive data-quality, sampling-preparation and "
            "integrity checks only."
        ),
        **tables,
    }
    return to_jsonable(summary)


# ---------------------------------------------------------------------------
# Figures and report
# ---------------------------------------------------------------------------


def _write_figures(dataset: EllipseDataset, summary: Mapping[str, Any], figures_dir: Path) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 150,
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
        }
    )
    created: list[str] = []

    # 1. Six analytic criteria score distributions, development vs test.
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5), sharex=True)
    positions = np.arange(len(SCORE_GRID))
    width = 0.38
    labels = [f"{value:.1f}" for value in SCORE_GRID]
    for ax, criterion in zip(axes.flat, CRITERIA):
        dev_props = [
            summary["score_distributions"]["development"][criterion]["proportions"][label]
            for label in labels
        ]
        test_props = [
            summary["score_distributions"]["test"][criterion]["proportions"][label]
            for label in labels
        ]
        ax.bar(positions - width / 2, dev_props, width, label="Development (n=3,911)", color="#3b6ea5")
        ax.bar(positions + width / 2, test_props, width, label="Test (n=2,571)", color="#d08c34")
        ax.set_title(criterion)
        ax.set_xticks(positions)
        ax.set_xticklabels(labels)
        ax.grid(axis="y", alpha=0.25)
    axes[0, 0].set_ylabel("Proportion")
    axes[1, 0].set_ylabel("Proportion")
    for ax in axes[1]:
        ax.set_xlabel("Score")
    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="upper center", ncol=2, frameon=False)
    fig.suptitle("ELLIPSE analytic criterion score distributions (descriptive)", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    path = figures_dir / "score_distributions_by_split.png"
    fig.savefig(path, bbox_inches="tight", metadata={"Software": "matplotlib"})
    plt.close(fig)
    created.append(path.name)

    # 2. Development human criterion Spearman correlation heatmap.
    corr = np.array(
        summary["human_criterion_correlations"]["spearman"]["matrix"], dtype=float
    )
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    image = ax.imshow(corr, vmin=min(0.0, float(np.nanmin(corr))), vmax=1.0, cmap="Blues")
    ax.set_xticks(range(len(CRITERIA)))
    ax.set_yticks(range(len(CRITERIA)))
    ax.set_xticklabels(CRITERIA, rotation=35, ha="right")
    ax.set_yticklabels(CRITERIA)
    for i in range(len(CRITERIA)):
        for j in range(len(CRITERIA)):
            ax.text(j, i, f"{corr[i, j]:.2f}", ha="center", va="center", fontsize=8)
    ax.set_title("Development human criterion Spearman correlations")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    path = figures_dir / "criterion_correlation_dev_spearman.png"
    fig.savefig(path, bbox_inches="tight", metadata={"Software": "matplotlib"})
    plt.close(fig)
    created.append(path.name)

    # 3. Essay character-length distributions.
    dev_chars = dataset.development[TEXT_COLUMN].str.len().to_numpy(dtype=float)
    test_chars = dataset.test[TEXT_COLUMN].str.len().to_numpy(dtype=float)
    bins = np.linspace(0, max(float(dev_chars.max()), float(test_chars.max())), 45)
    fig, ax = plt.subplots(figsize=(8.0, 4.5))
    ax.hist(dev_chars, bins=bins, density=True, alpha=0.55, label="Development (n=3,911)", color="#3b6ea5")
    ax.hist(test_chars, bins=bins, density=True, alpha=0.5, label="Test (n=2,571)", color="#d08c34", histtype="step", linewidth=1.8)
    ax.set_xlabel("Essay length (characters, exact original text)")
    ax.set_ylabel("Density")
    ax.set_title("Essay character-length distributions by official split")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    path = figures_dir / "essay_length_distributions.png"
    fig.savefig(path, bbox_inches="tight", metadata={"Software": "matplotlib"})
    plt.close(fig)
    created.append(path.name)

    # 4. Prompt frequencies.
    dev_prompts = {
        row["prompt"]: row["count"]
        for row in summary["prompt_frequencies"]["development"]["counts"]
    }
    test_prompts = {
        row["prompt"]: row["count"]
        for row in summary["prompt_frequencies"]["test"]["counts"]
    }
    prompts = sorted(set(dev_prompts) | set(test_prompts), key=lambda p: (-dev_prompts.get(p, 0), p))
    y = np.arange(len(prompts))
    fig, ax = plt.subplots(figsize=(8.5, 12.0))
    ax.barh(y - 0.2, [dev_prompts.get(p, 0) for p in prompts], height=0.4, label="Development", color="#3b6ea5")
    ax.barh(y + 0.2, [test_prompts.get(p, 0) for p in prompts], height=0.4, label="Test", color="#d08c34")
    ax.set_yticks(y)
    ax.set_yticklabels(prompts, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("Number of essays")
    ax.set_title("Writing prompt frequencies by official split")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    path = figures_dir / "prompt_frequencies.png"
    fig.savefig(path, bbox_inches="tight", metadata={"Software": "matplotlib"})
    plt.close(fig)
    created.append(path.name)

    # 5. Holistic Overall proficiency distributions and strata.
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    positions = np.arange(len(SCORE_GRID))
    for split, color, offset in (("development", "#3b6ea5", -0.2), ("test", "#d08c34", 0.2)):
        props = [
            summary["holistic_proficiency_levels"][split]["overall_proportions"][label]
            for label in labels
        ]
        axes[0].bar(positions + offset, props, 0.4, label=split.capitalize(), color=color)
    axes[0].set_xticks(positions)
    axes[0].set_xticklabels(labels)
    axes[0].set_xlabel("Holistic Overall score")
    axes[0].set_ylabel("Proportion")
    axes[0].set_title("Holistic proficiency levels")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False)

    strata_labels = [label for label, _, _ in PROFICIENCY_STRATA]
    strata_display = [label.replace("_", " ").replace(".", "–") for label in strata_labels]
    positions = np.arange(len(strata_labels))
    for split, color, offset in (("development", "#3b6ea5", -0.2), ("test", "#d08c34", 0.2)):
        counts = [
            summary["holistic_proficiency_levels"][split]["preliminary_proficiency_strata"][label]["count"]
            for label in strata_labels
        ]
        axes[1].bar(positions + offset, counts, 0.4, label=split.capitalize(), color=color)
    axes[1].set_xticks(positions)
    axes[1].set_xticklabels(strata_display)
    axes[1].set_ylabel("Number of essays")
    axes[1].set_title("Proposed sampling proficiency strata")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(frameon=False)
    fig.tight_layout()
    path = figures_dir / "holistic_proficiency_levels.png"
    fig.savefig(path, bbox_inches="tight", metadata={"Software": "matplotlib"})
    plt.close(fig)
    created.append(path.name)

    return created


def _format_eda_report(summary: Mapping[str, Any], figure_names: list[str]) -> str:
    lines = [
        "# T01 Exploratory Data Analysis Report (Public Aggregates)",
        "",
        "Development data are used for methodological planning. Held-out test tables are "
        "descriptive only (data quality, sampling preparation and integrity verification) "
        "and were not used to tune models, prompts or thresholds.",
        "",
        f"- Development essays: {summary['split_sizes']['development']:,}",
        f"- Test essays: {summary['split_sizes']['test']:,}",
        f"- Score grid: {summary['score_grid']}",
        "",
        "## Label means and development/test descriptive differences",
        "",
        "| Column | Dev mean | Test mean | Test - Dev | Dev SD | Test SD | TVD |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary["dev_test_comparison"]["labels"]:
        lines.append(
            f"| {row['column']} | {row['development_mean']:.3f} | {row['test_mean']:.3f} | "
            f"{row['mean_difference_test_minus_dev']:+.3f} | {row['development_std']:.3f} | "
            f"{row['test_std']:.3f} | {row['total_variation_distance']:.4f} |"
        )

    lines.extend(
        [
            "",
            "TVD = total variation distance between the two 9-level score distributions "
            "(0 = identical, 1 = disjoint support).",
            "",
            "## Holistic proficiency levels and preliminary strata",
            "",
        ]
    )
    strata_labels = [label for label, _, _ in PROFICIENCY_STRATA]
    lines.append("| Stratum | Development n (%) | Test n (%) |")
    lines.append("| --- | ---: | ---: |")
    for label in strata_labels:
        dev_s = summary["holistic_proficiency_levels"]["development"]["preliminary_proficiency_strata"][label]
        test_s = summary["holistic_proficiency_levels"]["test"]["preliminary_proficiency_strata"][label]
        lines.append(
            f"| {label} | {dev_s['count']} ({dev_s['proportion']:.2%}) | "
            f"{test_s['count']} ({test_s['proportion']:.2%}) |"
        )

    lines.extend(
        [
            "",
            "## Essay length (characters)",
            "",
            "| Split | Mean | SD | Q05 | Median | Q95 | Max |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for split in ("development", "test"):
        chars = summary["essay_lengths"][split]["characters"]
        lines.append(
            f"| {split} | {chars['mean']:.1f} | {chars['std']:.1f} | "
            f"{chars['quantiles']['q05']:.0f} | {chars['quantiles']['q50']:.0f} | "
            f"{chars['quantiles']['q95']:.0f} | {chars['max']:.0f} |"
        )

    lines.extend(
        [
            "",
            "## Writing prompts",
            "",
        ]
    )
    prompt_info = summary["dev_test_comparison"]["prompts"]
    lines.extend(
        [
            f"- Unique prompts: development {prompt_info['development_unique']}, "
            f"test {prompt_info['test_unique']}, shared {prompt_info['shared_prompt_count']}, "
            f"development-only {prompt_info['development_only_count']}, "
            f"test-only {prompt_info['test_only_count']}.",
            "- Full per-prompt frequency tables are in `tables/prompt_frequencies.json`.",
            "",
            "## Development human criterion Spearman correlations",
            "",
        ]
    )
    corr = summary["human_criterion_correlations"]["spearman"]
    criteria = corr["criteria_order"]
    lines.append("| | " + " | ".join(criteria) + " |")
    lines.append("| --- | " + " | ".join("---:" for _ in criteria) + " |")
    for name, row in zip(criteria, corr["matrix"]):
        lines.append(
            "| " + name + " | " + " | ".join("n/a" if value is None else f"{value:.3f}" for value in row) + " |"
        )

    lines.extend(
        [
            "",
            "## Missingness (non-zero entries)",
            "",
            "| Split | Column | Missing n | Missing fraction |",
            "| --- | --- | ---: | ---: |",
        ]
    )
    any_missing = False
    for split in ("development", "test"):
        for info in summary["missingness_summary"][split]:
            if info["missing_n"]:
                any_missing = True
                lines.append(
                    f"| {split} | {info['column']} | {info['missing_n']} | {info['missing_fraction']:.6f} |"
                )
    if not any_missing:
        lines.append("| — | none | 0 | 0 |")

    lines.extend(
        [
            "",
            "## Figures",
            "",
        ]
    )
    for name in figure_names:
        lines.append(f"- `figures/{name}`")
    lines.extend(
        [
            "",
            "## Full machine-readable tables",
            "",
            "Tables are written under `results/eda/tables/` and combined in "
            "`results/eda/eda_summary.json`. No essay text, student identifier or "
            "rater flag appears in public outputs.",
            "",
        ]
    )
    return "\n".join(lines)


def generate_eda(dataset: EllipseDataset, output_dir: str | Path) -> dict[str, Any]:
    """Generate public EDA tables, figures and markdown report."""
    out = Path(output_dir)
    tables_dir = out / "tables"
    figures_dir = out / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    summary = compute_eda(dataset)
    write_public_json(out / "eda_summary.json", summary)
    for table_name in (
        "score_distributions",
        "dev_test_comparison",
        "essay_lengths",
        "prompt_frequencies",
        "human_criterion_correlations",
        "score_level_frequencies",
        "missingness_summary",
        "holistic_proficiency_levels",
    ):
        write_public_json(tables_dir / f"{table_name}.json", summary[table_name])

    figure_names = _write_figures(dataset, summary, figures_dir)
    report = _format_eda_report(summary, figure_names)
    write_public_text(out / "EDA_Report.md", report)
    return {
        "output_dir": str(out),
        "tables_written": sorted(p.name for p in tables_dir.glob("*.json")),
        "figures_written": figure_names,
    }
