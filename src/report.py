"""
report.py

Phase-2 reporting utilities for the Protein Secondary Structure benchmarking project.

Responsibilities:
1) Generate results_summary.md (project root) using:
   - dataset info (from data integrity checks / loader return values)
   - metrics_test.csv and metrics_cv.csv
   - model configs (from models.py / config)
2) Export paper assets to paper_assets/:
   - Copy key figures (confusion matrices, calibration curves, metrics barplot)
   - Copy metrics CSVs
   - Generate LaTeX tables for metrics_test and metrics_cv

This module is designed to be called from main.py after Phase-1 experiments finish.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

from src.config import (
    PROJECT_ROOT,
    RESULTS_DIR,
    PAPER_ASSETS_DIR,
    DATASET_NAME,
    CALIBRATION_BINS,
    CV_FOLDS,
    RANDOM_STATE,
    MODEL_RANDOM_FOREST,
    MODEL_LINEAR_SVM,
    MODEL_GAUSSIAN_NB,
)
from src.utils import (
    ensure_dir,
    copy_file,
    log,
    print_section,
    require,
    LogStyle,
)


# =========================
# Data container
# =========================

@dataclass(frozen=True)
class DatasetSummary:
    """
    Small, paper-friendly dataset summary.

    Provide this from src.data.load_dataset(...) so the report can be generated
    without re-parsing the data file again.
    """
    name: str
    source: str
    n_samples: int
    n_features: int
    class_labels: List[str]
    class_counts: Dict[str, int]
    class_percents: Dict[str, float]


# =========================
# Internal helpers
# =========================

def _read_required_csv(path: Path) -> pd.DataFrame:
    require(path.exists(), f"Missing required file: {path}")
    df = pd.read_csv(path)
    require(len(df) > 0, f"CSV exists but is empty: {path}")
    return df


def _fmt_pct(x: float) -> str:
    return f"{x:.2f}%"


def _safe_float(x) -> float:
    try:
        return float(x)
    except Exception:
        return float("nan")


def _model_display_name(model_name: str) -> str:
    mapping = {
        MODEL_RANDOM_FOREST: "Random Forest",
        MODEL_LINEAR_SVM: "Linear SVM",
        MODEL_GAUSSIAN_NB: "Gaussian Naive Bayes",
    }
    return mapping.get(model_name, model_name)


def _canonical_model_order(model_name: str) -> int:
    order = {
        MODEL_RANDOM_FOREST: 0,
        MODEL_LINEAR_SVM: 1,
        MODEL_GAUSSIAN_NB: 2,
    }
    return order.get(model_name, 999)


def _markdown_table(df: pd.DataFrame) -> str:
    return df.to_markdown(index=False)


def _latex_table(df: pd.DataFrame, caption: str, label: str) -> str:
    # Minimal, robust LaTeX table (no extra packages required beyond booktabs typically).
    # If your Overleaf template lacks booktabs, it still compiles if you replace \toprule etc.
    latex = df.to_latex(
        index=False,
        escape=True,
        caption=caption,
        label=label,
        longtable=False,
        float_format="%.4f",
        bold_rows=False,
    )
    return latex


def _write_text(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")


def _copy_if_exists(src: Path, dst_dir: Path) -> None:
    if src.exists():
        copy_file(src, dst_dir / src.name)
    else:
        log(f"Skip missing asset (not found): {src}", level=LogStyle.warn)



# =========================
# Public API
# =========================

def export_paper_assets() -> None:
    """
    Copy key results artifacts into paper_assets/ for Overleaf / submission.

    Side effects:
        Writes/copies files into PAPER_ASSETS_DIR.
    """
    ensure_dir(PAPER_ASSETS_DIR)

    # Copy figures if present
    fig_names = [
        f"confusion_matrix_{MODEL_RANDOM_FOREST}.png",
        f"confusion_matrix_{MODEL_LINEAR_SVM}.png",
        f"confusion_matrix_{MODEL_GAUSSIAN_NB}.png",
        f"calibration_curve_{MODEL_RANDOM_FOREST}.png",
        f"calibration_curve_{MODEL_LINEAR_SVM}.png",
        f"calibration_curve_{MODEL_GAUSSIAN_NB}.png",
        "metrics_barplot.png",
    ]
    for name in fig_names:
        _copy_if_exists(RESULTS_DIR / name, PAPER_ASSETS_DIR)

    # Copy CSVs
    for name in ["metrics_test.csv", "metrics_cv.csv"]:
        _copy_if_exists(RESULTS_DIR / name, PAPER_ASSETS_DIR)


def generate_latex_tables(metrics_test_df: pd.DataFrame, metrics_cv_df: pd.DataFrame) -> None:
    """
    Generate LaTeX tables in paper_assets/ for Overleaf inclusion.

    Side effects:
        Writes:
            paper_assets/metrics_test_table.tex
            paper_assets/metrics_cv_table.tex
    """
    ensure_dir(PAPER_ASSETS_DIR)

    # --- Test table ---
    # Expected columns: model_name, accuracy, macro_precision, macro_recall, macro_f1, ece (ece optional)
    test_df = metrics_test_df.copy()
    require("model_name" in test_df.columns, "metrics_test_df must include model_name")

    # Rename model names for display
    test_df["model"] = test_df["model_name"].map(_model_display_name)
    cols = ["model", "accuracy", "macro_precision", "macro_recall", "macro_f1"]
    if "ece" in test_df.columns:
        cols.append("ece")
    test_df = test_df[cols].copy()

    test_tex = _latex_table(
        test_df,
        caption="Test set performance (macro-averaged metrics).",
        label="tab:metrics_test",
    )
    _write_text(PAPER_ASSETS_DIR / "metrics_test_table.tex", test_tex)
    log(f"Wrote LaTeX: {PAPER_ASSETS_DIR / 'metrics_test_table.tex'}", level=LogStyle.success)

    # --- CV table ---
    # Expected columns: model_name, accuracy_mean, accuracy_std, ... etc
    cv_df = metrics_cv_df.copy()
    require("model_name" in cv_df.columns, "metrics_cv_df must include model_name")

    cv_df["model"] = cv_df["model_name"].map(_model_display_name)

    # Create "mean ± std" columns for readability
    def pm(mean_col: str, std_col: str) -> pd.Series:
        return cv_df.apply(
            lambda r: f"{_safe_float(r[mean_col]):.4f} ± {_safe_float(r[std_col]):.4f}",
            axis=1,
        )

    cv_table = pd.DataFrame(
        {
            "model": cv_df["model"],
            "accuracy": pm("accuracy_mean", "accuracy_std"),
            "macro_precision": pm("macro_precision_mean", "macro_precision_std"),
            "macro_recall": pm("macro_recall_mean", "macro_recall_std"),
            "macro_f1": pm("macro_f1_mean", "macro_f1_std"),
        }
    )

    cv_tex = cv_table.to_latex(
        index=False,
        escape=True,
        caption=f"{CV_FOLDS}-fold stratified cross-validation on the training split (mean ± std).",
        label="tab:metrics_cv",
    )
    _write_text(PAPER_ASSETS_DIR / "metrics_cv_table.tex", cv_tex)
    log(f"Wrote LaTeX: {PAPER_ASSETS_DIR / 'metrics_cv_table.tex'}", level=LogStyle.success)


def _key_findings(metrics_test_df: pd.DataFrame, metrics_cv_df: pd.DataFrame) -> List[str]:
    """
    Generate conservative key findings based on produced metrics.

    Returns:
        List of bullets (strings)
    """
    bullets: List[str] = []

    df = metrics_test_df.copy()
    df = df.sort_values("model_name", key=lambda s: s.map(_canonical_model_order)).reset_index(drop=True)

    # Best accuracy and best macro_f1
    if "accuracy" in df.columns:
        best_acc_row = df.loc[df["accuracy"].astype(float).idxmax()]
        bullets.append(
            f"On this dataset, **{_model_display_name(best_acc_row['model_name'])}** achieved the highest test accuracy "
            f"({float(best_acc_row['accuracy']):.4f}) among the evaluated classical models."
        )

    if "macro_f1" in df.columns:
        best_f1_row = df.loc[df["macro_f1"].astype(float).idxmax()]
        bullets.append(
            f"Macro-averaged F1 was highest for **{_model_display_name(best_f1_row['model_name'])}** "
            f"({float(best_f1_row['macro_f1']):.4f}), indicating the strongest overall balance of precision and recall across classes."
        )

    # Calibration (lower ECE is better)
    if "ece" in df.columns and df["ece"].notna().any():
        best_ece_row = df.loc[df["ece"].astype(float).idxmin()]
        bullets.append(
            f"Calibration (top-label reliability) varied across models; the lowest ECE was observed for "
            f"**{_model_display_name(best_ece_row['model_name'])}** (ECE={float(best_ece_row['ece']):.4f})."
        )

    # CV stability (std range)
    if {"accuracy_std", "macro_f1_std"}.issubset(set(metrics_cv_df.columns)):
        cv = metrics_cv_df.copy()
        acc_std_min = float(cv["accuracy_std"].min())
        acc_std_max = float(cv["accuracy_std"].max())
        f1_std_min = float(cv["macro_f1_std"].min())
        f1_std_max = float(cv["macro_f1_std"].max())
        bullets.append(
            f"Across {CV_FOLDS}-fold stratified cross-validation on the training split, performance was generally stable "
            f"(accuracy std range: {acc_std_min:.4f}–{acc_std_max:.4f}; macro-F1 std range: {f1_std_min:.4f}–{f1_std_max:.4f})."
        )

    # Conservative methodological reminder
    bullets.append(
        "This study is a methodological benchmark of classical supervised classifiers on a public dataset; "
        "results should be interpreted as dataset-specific and not as state-of-the-art protein structure prediction."
    )

    return bullets[:6]


def generate_results_summary_md(
    dataset_summary: DatasetSummary,
    metrics_test_df: pd.DataFrame,
    metrics_cv_df: pd.DataFrame,
    out_path: Optional[Path] = None,
) -> Path:
    """
    Generate results_summary.md in project root.

    Args:
        dataset_summary: dataset metadata + class distribution
        metrics_test_df: DataFrame loaded/returned from evaluate.run_full_evaluation
        metrics_cv_df: DataFrame loaded/returned from evaluate.run_full_evaluation
        out_path: optional path; defaults to PROJECT_ROOT/results_summary.md

    Returns:
        Path of written markdown file.
    """
    if out_path is None:
        out_path = PROJECT_ROOT / "results_summary.md"

    # Prepare dataset section
    ds = dataset_summary
    class_lines = []
    for lab in ds.class_labels:
        c = ds.class_counts.get(lab, 0)
        p = ds.class_percents.get(lab, 0.0)
        class_lines.append(f"- {lab}: {c} ({_fmt_pct(p)})")

    # Prepare model configs section (keep conservative + exact)
    model_configs = [
        f"- Random Forest: n_estimators=100, max_depth=15, min_samples_split=5, random_state={RANDOM_STATE}",
        f"- Linear SVM: Pipeline(StandardScaler → SVC(kernel='linear', C=1.0, probability=True, random_state={RANDOM_STATE}))",
        "- Gaussian Naive Bayes: GaussianNB() (default parameters)",
        f"- Calibration bins: {CALIBRATION_BINS} (top-label confidence reliability diagram); ECE computed with {CALIBRATION_BINS} bins",
        f"- Split: stratified train/test with test_size=0.30 and random_state={RANDOM_STATE}",
        f"- Cross-validation: StratifiedKFold(n_splits={CV_FOLDS}, shuffle=True, random_state={RANDOM_STATE}) on training split only",
    ]

    # Create markdown tables (clean display names)
    test_df = metrics_test_df.copy()
    test_df = test_df.sort_values("model_name", key=lambda s: s.map(_canonical_model_order)).reset_index(drop=True)
    test_df.insert(0, "model", test_df["model_name"].map(_model_display_name))
    keep_cols = ["model", "accuracy", "macro_precision", "macro_recall", "macro_f1"]
    if "ece" in test_df.columns:
        keep_cols.append("ece")
    test_table = test_df[keep_cols].copy()

    cv_df = metrics_cv_df.copy()
    cv_df = cv_df.sort_values("model_name", key=lambda s: s.map(_canonical_model_order)).reset_index(drop=True)
    cv_df.insert(0, "model", cv_df["model_name"].map(_model_display_name))

    # For CV, show mean ± std columns
    def pm_df(mean_col: str, std_col: str) -> pd.Series:
        return cv_df.apply(
            lambda r: f"{_safe_float(r[mean_col]):.4f} ± {_safe_float(r[std_col]):.4f}",
            axis=1,
        )

    cv_table = pd.DataFrame(
        {
            "model": cv_df["model"],
            "accuracy": pm_df("accuracy_mean", "accuracy_std"),
            "macro_precision": pm_df("macro_precision_mean", "macro_precision_std"),
            "macro_recall": pm_df("macro_recall_mean", "macro_recall_std"),
            "macro_f1": pm_df("macro_f1_mean", "macro_f1_std"),
        }
    )

    findings = _key_findings(metrics_test_df, metrics_cv_df)
    findings_md = "\n".join([f"- {b}" for b in findings])

    md = f"""# Results Summary

## Dataset
- **Name:** {ds.name}
- **Source:** {ds.source}
- **Samples:** {ds.n_samples}
- **Features:** {ds.n_features}
- **Classes:** {len(ds.class_labels)}
- **Class distribution:**
{chr(10).join(class_lines)}

## Experimental Settings
{chr(10).join(model_configs)}

## Test Set Metrics
{_markdown_table(test_table)}

## Cross-Validation Stability (Train Split Only; mean ± std)
{_markdown_table(cv_table)}

## Key Findings (Conservative)
{findings_md}

## Outputs (for paper)
- Figures and CSVs: `results/`
- Paper-ready copies + LaTeX tables: `paper_assets/`
"""

    _write_text(out_path, md)
    log(f"Wrote: {out_path}", level=LogStyle.success)
    return out_path


def build_and_export_report(
    dataset_summary: DatasetSummary,
    metrics_test_path: Optional[Path] = None,
    metrics_cv_path: Optional[Path] = None,
) -> Path:
    """
    Convenience wrapper to:
    1) Read metrics from results/ (or use defaults)
    2) Export paper assets
    3) Generate LaTeX tables
    4) Generate results_summary.md

    Args:
        dataset_summary: DatasetSummary object
        metrics_test_path: defaults to results/metrics_test.csv
        metrics_cv_path: defaults to results/metrics_cv.csv

    Returns:
        Path to results_summary.md
    """
    print_section("PHASE 2 — REPORT GENERATION")

    if metrics_test_path is None:
        metrics_test_path = RESULTS_DIR / "metrics_test.csv"
    if metrics_cv_path is None:
        metrics_cv_path = RESULTS_DIR / "metrics_cv.csv"

    metrics_test_df = _read_required_csv(metrics_test_path)
    metrics_cv_df = _read_required_csv(metrics_cv_path)

    # Export paper assets (figures + csv)
    export_paper_assets()

    # LaTeX tables
    generate_latex_tables(metrics_test_df, metrics_cv_df)

    # Summary markdown
    out_md = generate_results_summary_md(
        dataset_summary=dataset_summary,
        metrics_test_df=metrics_test_df,
        metrics_cv_df=metrics_cv_df,
        out_path=PROJECT_ROOT / "results_summary.md",
    )

    log("Report generation complete.", level=LogStyle.success)
    return out_md

def generate_results_summary(
    metrics_test_df: pd.DataFrame,
    metrics_cv_df: pd.DataFrame,
    dataset_meta: dict,
    model_configs: dict,
) -> Path:
    """
    Compatibility wrapper expected by main.py.

    main.py calls generate_results_summary(...), but this module currently exposes:
      - generate_results_summary_md(...)
      - build_and_export_report(...)

    This wrapper converts dataset_meta -> DatasetSummary, writes results_summary.md,
    exports paper assets, and generates LaTeX tables.
    """
    class_counts = dataset_meta.get("class_counts", {}) or {}
    class_props = dataset_meta.get("class_proportions", {}) or {}

    class_labels = sorted([str(k) for k in class_counts.keys()], key=str)

    ds = DatasetSummary(
        name=str(dataset_meta.get("name", DATASET_NAME)),
        source=str(dataset_meta.get("source_url", dataset_meta.get("source", ""))),
        n_samples=int(dataset_meta.get("n_samples", 0)),
        n_features=int(dataset_meta.get("n_features", 0)),
        class_labels=class_labels,
        class_counts={str(k): int(v) for k, v in class_counts.items()},
        class_percents={str(k): float(v) * 100.0 for k, v in class_props.items()},
    )

    # Write markdown summary
    out_md = generate_results_summary_md(
        dataset_summary=ds,
        metrics_test_df=metrics_test_df,
        metrics_cv_df=metrics_cv_df,
        out_path=PROJECT_ROOT / "results_summary.md",
    )

    # Export assets + LaTeX
    export_paper_assets()
    generate_latex_tables(metrics_test_df, metrics_cv_df)

    return out_md

