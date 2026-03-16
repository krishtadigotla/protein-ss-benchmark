"""Reporting helpers for the Protein Secondary Structure benchmark."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import (
    CALIBRATION_BINS,
    CV_FOLDS,
    DATASET_NAME,
    PROJECT_ROOT,
    RANDOM_STATE,
    RESULTS_DIR,
    TEST_SIZE,
    model_display_name,
    model_sort_key,
)
from src.utils import LogStyle, ensure_dir, log


@dataclass(frozen=True)
class DatasetSummary:
    """Report-friendly dataset metadata."""

    name: str
    source: str
    doi: str
    download_source: str
    n_samples: int
    n_features: int
    class_labels: list[str]
    class_counts: dict[str, int]
    class_percents: dict[str, float]


def _write_text(path: Path, content: str) -> None:
    """Write UTF-8 text content to disk."""
    path.write_text(content, encoding="utf-8")


def _safe_float(value: Any) -> float:
    """Convert a value to float, falling back to NaN."""
    try:
        return float(value)
    except Exception:
        return float("nan")


def _format_decimal(value: Any) -> str:
    """Format a numeric value for markdown and LaTeX tables."""
    return f"{_safe_float(value):.4f}"


def _format_percent(value: float) -> str:
    """Format a percentage value with two decimal places."""
    return f"{value:.2f}%"


def _markdown_table(frame: pd.DataFrame) -> str:
    """Render a small markdown table without requiring tabulate."""
    columns = [str(column) for column in frame.columns]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]

    for row in frame.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(str(value) for value in row) + " |")

    return "\n".join(lines)


def _sorted_models(frame: pd.DataFrame) -> pd.DataFrame:
    """Sort a metrics frame in the canonical model order."""
    return frame.sort_values(
        "model_name",
        key=lambda column: column.map(model_sort_key),
    ).reset_index(drop=True)


def _build_dataset_summary(dataset_meta: dict[str, Any]) -> DatasetSummary:
    """Normalize dataset metadata from the runtime pipeline."""
    class_counts_raw = dataset_meta.get("class_counts", {}) or {}
    class_counts = {str(label): int(count) for label, count in class_counts_raw.items()}

    n_samples = int(dataset_meta.get("n_samples", 0))
    class_labels = dataset_meta.get("class_labels") or sorted(class_counts, key=str)

    class_proportions_raw = dataset_meta.get("class_proportions", {}) or {}
    class_percents = {
        str(label): float(
            class_proportions_raw.get(label, class_counts[label] / n_samples)
        )
        * 100.0
        for label in class_labels
    }

    return DatasetSummary(
        name=str(dataset_meta.get("name", DATASET_NAME)),
        source=str(dataset_meta.get("source_url", dataset_meta.get("source", ""))),
        doi=str(dataset_meta.get("doi_url", "")),
        download_source=str(dataset_meta.get("download_url", "")),
        n_samples=n_samples,
        n_features=int(dataset_meta.get("n_features", 0)),
        class_labels=[str(label) for label in class_labels],
        class_counts=class_counts,
        class_percents=class_percents,
    )


def _build_experimental_settings(model_configs: dict[str, dict[str, Any]]) -> list[str]:
    """Render the model and evaluation settings section for the summary report."""
    random_forest = model_configs.get("random_forest", {}).get("params", {})
    linear_svm = model_configs.get("linear_svm", {}).get("params", {})
    gaussian_nb = model_configs.get("gaussian_nb", {}).get("params", {})

    svm_classifier = linear_svm.get("classifier", {})
    svm_scaler = linear_svm.get("scaler", "StandardScaler")

    settings = [
        (
            "- Random Forest: "
            f"n_estimators={random_forest.get('n_estimators', 100)}, "
            f"max_depth={random_forest.get('max_depth', 15)}, "
            f"min_samples_split={random_forest.get('min_samples_split', 5)}, "
            f"random_state={random_forest.get('random_state', RANDOM_STATE)}"
        ),
        (
            "- Linear SVM: "
            f"Pipeline({svm_scaler} -> "
            f"SVC(kernel='{svm_classifier.get('kernel', 'linear')}', "
            f"C={svm_classifier.get('C', 1.0)}, "
            f"probability={svm_classifier.get('probability', True)}, "
            f"random_state={svm_classifier.get('random_state', RANDOM_STATE)}))"
        ),
        (
            "- Gaussian Naive Bayes: "
            f"{gaussian_nb.get('variant', 'default')} parameters"
        ),
        (
            f"- Calibration bins: {CALIBRATION_BINS} "
            "(top-label confidence reliability diagram)"
        ),
        (
            f"- Split: stratified train/test with test_size={TEST_SIZE:.2f} "
            f"and random_state={RANDOM_STATE}"
        ),
        (
            f"- Cross-validation: StratifiedKFold(n_splits={CV_FOLDS}, "
            f"shuffle=True, random_state={RANDOM_STATE}) on training split only"
        ),
    ]

    return settings


def _build_test_table(metrics_test_df: pd.DataFrame) -> pd.DataFrame:
    """Format the held-out test metrics for markdown/LaTeX export."""
    sorted_frame = _sorted_models(metrics_test_df).copy()
    sorted_frame["model"] = sorted_frame["model_name"].map(model_display_name)

    table = sorted_frame[
        ["model", "accuracy", "macro_precision", "macro_recall", "macro_f1"]
    ].copy()
    if "ece" in sorted_frame.columns:
        table["ece"] = sorted_frame["ece"]

    for column in table.columns:
        if column != "model":
            table[column] = table[column].map(_format_decimal)

    return table


def _build_cv_table(metrics_cv_df: pd.DataFrame) -> pd.DataFrame:
    """Format the cross-validation metrics for markdown/LaTeX export."""
    sorted_frame = _sorted_models(metrics_cv_df).copy()
    sorted_frame["model"] = sorted_frame["model_name"].map(model_display_name)

    def format_mean_std(mean_column: str, std_column: str) -> pd.Series:
        return sorted_frame.apply(
            lambda row: (
                f"{_safe_float(row[mean_column]):.4f} +/- "
                f"{_safe_float(row[std_column]):.4f}"
            ),
            axis=1,
        )

    return pd.DataFrame(
        {
            "model": sorted_frame["model"],
            "accuracy": format_mean_std("accuracy_mean", "accuracy_std"),
            "macro_precision": format_mean_std(
                "macro_precision_mean",
                "macro_precision_std",
            ),
            "macro_recall": format_mean_std("macro_recall_mean", "macro_recall_std"),
            "macro_f1": format_mean_std("macro_f1_mean", "macro_f1_std"),
        }
    )


def _key_findings(
    metrics_test_df: pd.DataFrame,
    metrics_cv_df: pd.DataFrame,
) -> list[str]:
    """Generate concise findings from the metrics tables."""
    findings: list[str] = []
    sorted_test = _sorted_models(metrics_test_df)

    best_accuracy = sorted_test.loc[sorted_test["accuracy"].astype(float).idxmax()]
    findings.append(
        (
            f"On this dataset, **{model_display_name(best_accuracy['model_name'])}** "
            f"achieved the highest test accuracy ({float(best_accuracy['accuracy']):.4f})."
        )
    )

    best_f1 = sorted_test.loc[sorted_test["macro_f1"].astype(float).idxmax()]
    findings.append(
        (
            f"Macro-averaged F1 was highest for "
            f"**{model_display_name(best_f1['model_name'])}** "
            f"({float(best_f1['macro_f1']):.4f})."
        )
    )

    if "ece" in sorted_test.columns and sorted_test["ece"].notna().any():
        best_ece = sorted_test.loc[sorted_test["ece"].astype(float).idxmin()]
        findings.append(
            (
                f"The lowest expected calibration error was observed for "
                f"**{model_display_name(best_ece['model_name'])}** "
                f"(ECE={float(best_ece['ece']):.4f})."
            )
        )

    if {"accuracy_std", "macro_f1_std"}.issubset(metrics_cv_df.columns):
        accuracy_std_min = float(metrics_cv_df["accuracy_std"].min())
        accuracy_std_max = float(metrics_cv_df["accuracy_std"].max())
        macro_f1_std_min = float(metrics_cv_df["macro_f1_std"].min())
        macro_f1_std_max = float(metrics_cv_df["macro_f1_std"].max())
        findings.append(
            (
                f"Cross-validation was stable overall "
                f"(accuracy std: {accuracy_std_min:.4f} to {accuracy_std_max:.4f}; "
                f"macro-F1 std: {macro_f1_std_min:.4f} to {macro_f1_std_max:.4f})."
            )
        )

    findings.append(
        (
            "This benchmark is intended as a classical-model baseline on a public "
            "dataset, not as a state-of-the-art protein structure prediction system."
        )
    )

    return findings


def generate_latex_tables(
    metrics_test_df: pd.DataFrame,
    metrics_cv_df: pd.DataFrame,
) -> None:
    """Write report-ready LaTeX tables into `results/`."""
    ensure_dir(RESULTS_DIR)

    test_table = _build_test_table(metrics_test_df)
    test_latex = test_table.to_latex(
        index=False,
        escape=True,
        caption="Test set performance (macro-averaged metrics).",
        label="tab:metrics_test",
    )
    _write_text(RESULTS_DIR / "metrics_test_table.tex", test_latex)

    cv_table = _build_cv_table(metrics_cv_df)
    cv_latex = cv_table.to_latex(
        index=False,
        escape=True,
        caption=(
            f"{CV_FOLDS}-fold stratified cross-validation on the training split "
            "(mean +/- std)."
        ),
        label="tab:metrics_cv",
    )
    _write_text(RESULTS_DIR / "metrics_cv_table.tex", cv_latex)


def generate_results_summary(
    metrics_test_df: pd.DataFrame,
    metrics_cv_df: pd.DataFrame,
    dataset_meta: dict[str, Any],
    model_configs: dict[str, dict[str, Any]],
) -> Path:
    """Write `results_summary.md` and the companion tables into `results/`."""
    dataset_summary = _build_dataset_summary(dataset_meta)
    test_table = _build_test_table(metrics_test_df)
    cv_table = _build_cv_table(metrics_cv_df)
    findings = _key_findings(metrics_test_df, metrics_cv_df)
    settings = _build_experimental_settings(model_configs)

    class_lines = [
        (
            f"- {label}: {dataset_summary.class_counts[label]} "
            f"({_format_percent(dataset_summary.class_percents[label])})"
        )
        for label in dataset_summary.class_labels
    ]
    download_source_line = ""
    if dataset_summary.download_source:
        download_source_line = (
            f"- **Download archive:** {dataset_summary.download_source}\n"
        )
    doi_line = ""
    if dataset_summary.doi:
        doi_line = f"- **DOI:** {dataset_summary.doi}\n"

    markdown = f"""# Results Summary

## Dataset
- **Name:** {dataset_summary.name}
- **Source page:** {dataset_summary.source}
{doi_line}{download_source_line}- **Samples:** {dataset_summary.n_samples}
- **Features:** {dataset_summary.n_features}
- **Classes:** {len(dataset_summary.class_labels)}
- **Class distribution:**
{chr(10).join(class_lines)}

## Experimental Settings
{chr(10).join(settings)}

## Test Set Metrics
{_markdown_table(test_table)}

## Cross-Validation Stability (Train Split Only; mean +/- std)
{_markdown_table(cv_table)}

## Key Findings
{chr(10).join(f"- {finding}" for finding in findings)}

## Outputs
- Generated figures, CSVs, and LaTeX tables: `results/`
"""

    output_path = PROJECT_ROOT / "results_summary.md"
    _write_text(output_path, markdown)
    log(f"Wrote: {output_path}", level=LogStyle.success)

    generate_latex_tables(metrics_test_df, metrics_cv_df)
    return output_path
