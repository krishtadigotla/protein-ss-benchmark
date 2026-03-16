"""
evaluate.py

Training + evaluation utilities for the Protein Secondary Structure benchmarking project.

This module produces ALL Phase-1 experimental outputs under results/:
- metrics_test.csv
- metrics_cv.csv
- per_class_metrics_<model>.csv
- confusion_matrix_<model>.png
- calibration_curve_<model>.png
- metrics_barplot.png

Key design principles:
- Reproducibility (fixed RANDOM_STATE, fixed CV folds)
- No leakage (SVM must be a Pipeline with StandardScaler — handled in models.py)
- Conservative reporting (macro metrics + per-class + calibration + ECE)
- Robust plotting + file outputs for direct insertion into the paper
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.base import BaseEstimator
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from sklearn.model_selection import StratifiedKFold, train_test_split, cross_validate

from src.config import (
    RESULTS_DIR,
    FIG_DPI,
    RANDOM_STATE,
    TEST_SIZE,
    CV_FOLDS,
    CALIBRATION_BINS,
    MODEL_RANDOM_FOREST,
    MODEL_LINEAR_SVM,
    MODEL_GAUSSIAN_NB,
)
from src.utils import ensure_dir, log, print_section, require, LogStyle


# =========================
# Data containers
# =========================

@dataclass(frozen=True)
class TestMetrics:
    model_name: str
    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    ece: float


@dataclass(frozen=True)
class CVMetrics:
    model_name: str
    accuracy_mean: float
    accuracy_std: float
    macro_precision_mean: float
    macro_precision_std: float
    macro_recall_mean: float
    macro_recall_std: float
    macro_f1_mean: float
    macro_f1_std: float


# =========================
# Split
# =========================

def split_data(X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Stratified train/test split (70/30 by default) with fixed RANDOM_STATE.

    Returns:
        X_train, X_test, y_train, y_test
    """
    require(X.ndim == 2, f"Expected X to be 2D, got shape={X.shape}")
    require(y.ndim == 1, f"Expected y to be 1D, got shape={y.shape}")
    require(X.shape[0] == y.shape[0], "X and y must have same number of rows.")

    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )


# =========================
# Metrics helpers
# =========================

def _macro_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float, float, float]:
    """
    Compute accuracy and macro-averaged precision/recall/F1.

    Returns:
        accuracy, macro_precision, macro_recall, macro_f1
    """
    acc = float(accuracy_score(y_true, y_pred))
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    return acc, float(p), float(r), float(f1)


def per_class_metrics_df(y_true: np.ndarray, y_pred: np.ndarray, labels: List) -> pd.DataFrame:
    """
    Produce per-class precision/recall/F1/support as a DataFrame.

    Args:
        labels: ordered list of class labels for stable table ordering.

    Returns:
        DataFrame with columns: label, precision, recall, f1, support
    """
    p, r, f1, sup = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        average=None,
        zero_division=0,
    )
    return pd.DataFrame(
        {
            "label": [str(l) for l in labels],
            "precision": p.astype(float),
            "recall": r.astype(float),
            "f1": f1.astype(float),
            "support": sup.astype(int),
        }
    )


# =========================
# Calibration / ECE (multiclass using top-label confidence)
# =========================

def compute_ece_multiclass(y_true_idx: np.ndarray, proba: np.ndarray, n_bins: int = 10) -> float:
    """
    Expected Calibration Error (ECE) for multiclass using top-label confidence.

    For each sample i:
        confidence_i = max_j p(y=j|x_i)
        prediction_i = argmax_j p(y=j|x_i)
        correct_i    = 1(prediction_i == y_true_idx_i)

    Bin by confidence into n_bins bins and compute:
        ECE = sum_k (n_k / n) * |acc_k - conf_k|

    Args:
        y_true_idx: integer-coded labels in [0..K-1], shape (n_samples,)
        proba: predicted probabilities, shape (n_samples, n_classes)
        n_bins: number of bins

    Returns:
        ECE in [0, 1]
    """
    require(proba.ndim == 2, f"proba must be 2D, got {proba.shape}")
    require(proba.shape[0] == y_true_idx.shape[0], "proba and y_true must align")

    confidences = np.max(proba, axis=1)
    preds = np.argmax(proba, axis=1)
    correct = (preds == y_true_idx).astype(float)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(confidences))

    for b in range(n_bins):
        lo, hi = bin_edges[b], bin_edges[b + 1]
        if b == n_bins - 1:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences >= lo) & (confidences < hi)

        if not np.any(mask):
            continue

        bin_conf = float(np.mean(confidences[mask]))
        bin_acc = float(np.mean(correct[mask]))
        bin_weight = float(np.sum(mask)) / n
        ece += bin_weight * abs(bin_acc - bin_conf)

    return float(ece)


def calibration_curve_points(y_true_idx: np.ndarray, proba: np.ndarray, n_bins: int = 10) -> Tuple[np.ndarray, np.ndarray]:
    """
    Reliability diagram points (top-label confidence):
        x = mean confidence in bin
        y = empirical accuracy in bin

    Bins with no samples are omitted.
    """
    confidences = np.max(proba, axis=1)
    preds = np.argmax(proba, axis=1)
    correct = (preds == y_true_idx).astype(float)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    confs: List[float] = []
    accs: List[float] = []

    for b in range(n_bins):
        lo, hi = bin_edges[b], bin_edges[b + 1]
        if b == n_bins - 1:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences >= lo) & (confidences < hi)

        if not np.any(mask):
            continue

        confs.append(float(np.mean(confidences[mask])))
        accs.append(float(np.mean(correct[mask])))

    return np.array(confs, dtype=float), np.array(accs, dtype=float)


# =========================
# Plotting
# =========================

def plot_confusion_matrix(cm: np.ndarray, labels: List, title: str, out_path: str) -> None:
    """Save a confusion matrix heatmap as PNG."""
    ensure_dir(RESULTS_DIR)

    plt.figure(figsize=(9, 7))
    sns.heatmap(
        cm,
        annot=False,
        cmap="Blues",
        xticklabels=[str(l) for l in labels],
        yticklabels=[str(l) for l in labels],
        cbar=True,
    )
    plt.title(title)
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.tight_layout()
    plt.savefig(out_path, dpi=FIG_DPI)
    plt.close()


def plot_calibration_curve(y_true_idx: np.ndarray, proba: np.ndarray, title: str, out_path: str, n_bins: int = 10) -> float:
    """
    Plot multiclass reliability diagram using top-label confidence and return ECE.
    """
    ensure_dir(RESULTS_DIR)

    ece = compute_ece_multiclass(y_true_idx, proba, n_bins=n_bins)
    confs, accs = calibration_curve_points(y_true_idx, proba, n_bins=n_bins)

    plt.figure(figsize=(7, 6))
    plt.plot([0, 1], [0, 1], linestyle="--")  # perfect calibration reference
    plt.plot(confs, accs, marker="o")
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.xlabel("Mean predicted confidence (top-label)")
    plt.ylabel("Empirical accuracy")
    plt.title(f"{title}\nECE={ece:.4f}")
    plt.tight_layout()
    plt.savefig(out_path, dpi=FIG_DPI)
    plt.close()

    return float(ece)


def plot_metrics_barplot(metrics_df: pd.DataFrame, out_path: str) -> None:
    """
    Bar chart comparing test metrics across models.
    Expects columns:
        model_name, accuracy, macro_precision, macro_recall, macro_f1
    """
    ensure_dir(RESULTS_DIR)

    plot_df = metrics_df.melt(
        id_vars=["model_name"],
        value_vars=["accuracy", "macro_precision", "macro_recall", "macro_f1"],
        var_name="metric",
        value_name="value",
    )

    plt.figure(figsize=(10, 6))
    sns.barplot(data=plot_df, x="model_name", y="value", hue="metric")
    plt.ylim(0, 1)
    plt.xlabel("Model")
    plt.ylabel("Score")
    plt.title("Test Set Performance Comparison (Macro Metrics)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=FIG_DPI)
    plt.close()


# =========================
# Core evaluation
# =========================

def _label_to_index_mapping(labels: List) -> Dict:
    """Map original labels to integer indices [0..K-1]."""
    return {lab: i for i, lab in enumerate(labels)}


def evaluate_single_model(
    model: BaseEstimator,
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    labels: List,
) -> Tuple[TestMetrics, pd.DataFrame]:
    """
    Train a model on train split, evaluate on test split, and write plots/csvs.

    Side effects:
        - results/per_class_metrics_<model>.csv
        - results/confusion_matrix_<model>.png
        - results/calibration_curve_<model>.png

    Returns:
        TestMetrics, per_class_df
    """
    ensure_dir(RESULTS_DIR)

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc, mp, mr, mf1 = _macro_metrics(y_test, y_pred)

    # Per-class metrics CSV
    per_class_df = per_class_metrics_df(y_test, y_pred, labels=labels)
    (RESULTS_DIR / f"per_class_metrics_{model_name}.csv").write_text("")  # ensure path exists
    per_class_out = RESULTS_DIR / f"per_class_metrics_{model_name}.csv"
    per_class_df.to_csv(per_class_out, index=False)

    # Confusion matrix PNG
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    cm_out = RESULTS_DIR / f"confusion_matrix_{model_name}.png"
    plot_confusion_matrix(cm, labels, f"Confusion Matrix — {model_name}", str(cm_out))

    # Calibration PNG + ECE
    require(
        hasattr(model, "predict_proba"),
        f"Model {model_name} does not support predict_proba(). "
        "For SVM ensure probability=True (handled in models.py).",
    )
    proba = model.predict_proba(X_test)

    label_to_idx = _label_to_index_mapping(labels)
    y_test_idx = np.array([label_to_idx[v] for v in y_test], dtype=int)

    cal_out = RESULTS_DIR / f"calibration_curve_{model_name}.png"
    ece = plot_calibration_curve(
        y_true_idx=y_test_idx,
        proba=proba,
        title=f"Calibration Curve — {model_name}",
        out_path=str(cal_out),
        n_bins=CALIBRATION_BINS,
    )

    return (
        TestMetrics(
            model_name=model_name,
            accuracy=acc,
            macro_precision=mp,
            macro_recall=mr,
            macro_f1=mf1,
            ece=ece,
        ),
        per_class_df,
    )


def run_cross_validation(models: Dict[str, BaseEstimator], X_train: np.ndarray, y_train: np.ndarray) -> List[CVMetrics]:
    """
    Stratified k-fold cross-validation on TRAINING DATA ONLY.

    Returns:
        List of CVMetrics for each model
    """
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "accuracy": "accuracy",
        "macro_precision": "precision_macro",
        "macro_recall": "recall_macro",
        "macro_f1": "f1_macro",
    }

    out: List[CVMetrics] = []

    for model_name, model in models.items():
        res = cross_validate(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
            return_train_score=False,
        )

        out.append(
            CVMetrics(
                model_name=model_name,
                accuracy_mean=float(np.mean(res["test_accuracy"])),
                accuracy_std=float(np.std(res["test_accuracy"], ddof=0)),
                macro_precision_mean=float(np.mean(res["test_macro_precision"])),
                macro_precision_std=float(np.std(res["test_macro_precision"], ddof=0)),
                macro_recall_mean=float(np.mean(res["test_macro_recall"])),
                macro_recall_std=float(np.std(res["test_macro_recall"], ddof=0)),
                macro_f1_mean=float(np.mean(res["test_macro_f1"])),
                macro_f1_std=float(np.std(res["test_macro_f1"], ddof=0)),
            )
        )

    return out


def run_full_evaluation(
    models: Dict[str, BaseEstimator],
    X: np.ndarray,
    y: np.ndarray,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, pd.DataFrame]]:
    """
    Full evaluation pipeline:
    - Split data
    - Evaluate each model on test set (metrics + plots + per-class CSV)
    - Run CV on training set only
    - Save metrics_test.csv, metrics_cv.csv, metrics_barplot.png

    Returns:
        metrics_test_df, metrics_cv_df, per_class_dfs
    """
    ensure_dir(RESULTS_DIR)

    print_section("SPLITTING DATA")
    X_train, X_test, y_train, y_test = split_data(X, y)

    # Stable label ordering for consistent tables/plots
    labels = list(np.unique(y))
    labels = sorted(labels, key=lambda v: str(v))

    log(
        f"Train size: {X_train.shape[0]} | Test size: {X_test.shape[0]} | Classes: {len(labels)}",
        level=LogStyle.info,
    )

    # Test set evaluation
    print_section("TEST SET EVALUATION")
    test_rows: List[dict] = []
    per_class_dfs: Dict[str, pd.DataFrame] = {}

    for model_name, model in models.items():
        log(f"Evaluating model: {model_name}", level=LogStyle.info)
        tm, per_df = evaluate_single_model(
            model=model,
            model_name=model_name,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            labels=labels,
        )
        per_class_dfs[model_name] = per_df
        test_rows.append(
            {
                "model_name": tm.model_name,
                "accuracy": tm.accuracy,
                "macro_precision": tm.macro_precision,
                "macro_recall": tm.macro_recall,
                "macro_f1": tm.macro_f1,
                "ece": tm.ece,
            }
        )
        log(f"{model_name}: acc={tm.accuracy:.4f} macroF1={tm.macro_f1:.4f} ece={tm.ece:.4f}", level=LogStyle.success)

    metrics_test_df = pd.DataFrame(test_rows).sort_values("model_name").reset_index(drop=True)
    metrics_test_path = RESULTS_DIR / "metrics_test.csv"
    metrics_test_df.to_csv(metrics_test_path, index=False)
    log(f"Wrote: {metrics_test_path}", level=LogStyle.success)

    # Metrics barplot (exclude ECE)
    barplot_path = RESULTS_DIR / "metrics_barplot.png"
    plot_metrics_barplot(
        metrics_df=metrics_test_df[["model_name", "accuracy", "macro_precision", "macro_recall", "macro_f1"]],
        out_path=str(barplot_path),
    )
    log(f"Wrote: {barplot_path}", level=LogStyle.success)

    # Cross-validation (train only)
    print_section("CROSS-VALIDATION (TRAIN ONLY)")
    cv_metrics = run_cross_validation(models=models, X_train=X_train, y_train=y_train)

    cv_rows = [
        {
            "model_name": c.model_name,
            "accuracy_mean": c.accuracy_mean,
            "accuracy_std": c.accuracy_std,
            "macro_precision_mean": c.macro_precision_mean,
            "macro_precision_std": c.macro_precision_std,
            "macro_recall_mean": c.macro_recall_mean,
            "macro_recall_std": c.macro_recall_std,
            "macro_f1_mean": c.macro_f1_mean,
            "macro_f1_std": c.macro_f1_std,
        }
        for c in cv_metrics
    ]

    metrics_cv_df = pd.DataFrame(cv_rows).sort_values("model_name").reset_index(drop=True)
    metrics_cv_path = RESULTS_DIR / "metrics_cv.csv"
    metrics_cv_df.to_csv(metrics_cv_path, index=False)
    log(f"Wrote: {metrics_cv_path}", level=LogStyle.success)

    return metrics_test_df, metrics_cv_df, per_class_dfs


def canonical_model_order(model_name: str) -> int:
    """Canonical order used in paper tables."""
    order = {
        MODEL_RANDOM_FOREST: 0,
        MODEL_LINEAR_SVM: 1,
        MODEL_GAUSSIAN_NB: 2,
    }
    return order.get(model_name, 999)
