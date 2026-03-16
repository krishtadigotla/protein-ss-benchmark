"""Training, evaluation, and artifact generation for the benchmark."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import BaseEstimator
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split

from src.config import (
    CALIBRATION_BINS,
    CONFUSION_MATRIX_CMAP,
    CV_FOLDS,
    FIG_DPI,
    MODEL_GAUSSIAN_NB,
    MODEL_LINEAR_SVM,
    MODEL_RANDOM_FOREST,
    RANDOM_STATE,
    RESULTS_DIR,
    TEST_SIZE,
    model_display_name,
    model_sort_key,
)
from src.utils import LogStyle, ensure_dir, log, print_section, require


@dataclass(frozen=True)
class TestMetrics:
    """Held-out test metrics for a single model."""

    model_name: str
    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    ece: float


@dataclass(frozen=True)
class CVMetrics:
    """Cross-validation metrics for a single model."""

    model_name: str
    accuracy_mean: float
    accuracy_std: float
    macro_precision_mean: float
    macro_precision_std: float
    macro_recall_mean: float
    macro_recall_std: float
    macro_f1_mean: float
    macro_f1_std: float


def split_data(
    features: np.ndarray,
    labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Perform a reproducible stratified train/test split."""
    require(features.ndim == 2, f"Expected 2D features, got {features.shape}")
    require(labels.ndim == 1, f"Expected 1D labels, got {labels.shape}")
    require(
        features.shape[0] == labels.shape[0],
        "Features and labels must contain the same number of rows.",
    )

    return train_test_split(
        features,
        labels,
        test_size=TEST_SIZE,
        stratify=labels,
        random_state=RANDOM_STATE,
    )


def _macro_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> tuple[float, float, float, float]:
    """Compute accuracy and macro-averaged precision/recall/F1."""
    accuracy = float(accuracy_score(y_true, y_pred))
    precision, recall, f1_score, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )
    return accuracy, float(precision), float(recall), float(f1_score)


def per_class_metrics_df(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: list[str],
) -> pd.DataFrame:
    """Build a per-class metrics table for export."""
    precision, recall, f1_score, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        average=None,
        zero_division=0,
    )
    return pd.DataFrame(
        {
            "label": [str(label) for label in labels],
            "precision": precision.astype(float),
            "recall": recall.astype(float),
            "f1": f1_score.astype(float),
            "support": support.astype(int),
        }
    )


def compute_ece_multiclass(
    y_true_idx: np.ndarray,
    probabilities: np.ndarray,
    n_bins: int = CALIBRATION_BINS,
) -> float:
    """Compute multiclass expected calibration error with top-label confidence."""
    require(
        probabilities.ndim == 2, f"Expected 2D probabilities, got {probabilities.shape}"
    )
    require(
        probabilities.shape[0] == y_true_idx.shape[0],
        "Predictions and labels must align.",
    )

    confidences = np.max(probabilities, axis=1)
    predictions = np.argmax(probabilities, axis=1)
    correct = (predictions == y_true_idx).astype(float)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    sample_count = float(len(confidences))

    for index in range(n_bins):
        lower, upper = bin_edges[index], bin_edges[index + 1]
        if index == n_bins - 1:
            mask = (confidences >= lower) & (confidences <= upper)
        else:
            mask = (confidences >= lower) & (confidences < upper)

        if not np.any(mask):
            continue

        mean_confidence = float(np.mean(confidences[mask]))
        mean_accuracy = float(np.mean(correct[mask]))
        weight = float(np.sum(mask)) / sample_count
        ece += weight * abs(mean_accuracy - mean_confidence)

    return float(ece)


def calibration_curve_points(
    y_true_idx: np.ndarray,
    probabilities: np.ndarray,
    n_bins: int = CALIBRATION_BINS,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the reliability-diagram coordinates for top-label confidence."""
    confidences = np.max(probabilities, axis=1)
    predictions = np.argmax(probabilities, axis=1)
    correct = (predictions == y_true_idx).astype(float)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    mean_confidences: list[float] = []
    mean_accuracies: list[float] = []

    for index in range(n_bins):
        lower, upper = bin_edges[index], bin_edges[index + 1]
        if index == n_bins - 1:
            mask = (confidences >= lower) & (confidences <= upper)
        else:
            mask = (confidences >= lower) & (confidences < upper)

        if not np.any(mask):
            continue

        mean_confidences.append(float(np.mean(confidences[mask])))
        mean_accuracies.append(float(np.mean(correct[mask])))

    return np.array(mean_confidences, dtype=float), np.array(
        mean_accuracies, dtype=float
    )


def plot_confusion_matrix(
    confusion: np.ndarray,
    labels: list[str],
    title: str,
    output_path: Path,
) -> None:
    """Save a confusion matrix heatmap as a PNG."""
    ensure_dir(RESULTS_DIR)

    plt.figure(figsize=(9, 7))
    sns.heatmap(
        confusion,
        annot=False,
        cmap=CONFUSION_MATRIX_CMAP,
        xticklabels=[str(label) for label in labels],
        yticklabels=[str(label) for label in labels],
        cbar=True,
    )
    plt.title(title)
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.tight_layout()
    plt.savefig(output_path, dpi=FIG_DPI)
    plt.close()


def plot_calibration_curve(
    y_true_idx: np.ndarray,
    probabilities: np.ndarray,
    title: str,
    output_path: Path,
    n_bins: int = CALIBRATION_BINS,
) -> float:
    """Plot a top-label reliability diagram and return the ECE."""
    ensure_dir(RESULTS_DIR)

    ece = compute_ece_multiclass(y_true_idx, probabilities, n_bins=n_bins)
    mean_confidences, mean_accuracies = calibration_curve_points(
        y_true_idx,
        probabilities,
        n_bins=n_bins,
    )

    plt.figure(figsize=(7, 6))
    plt.plot([0, 1], [0, 1], linestyle="--", color="black")
    plt.plot(mean_confidences, mean_accuracies, marker="o")
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.xlabel("Mean predicted confidence (top-label)")
    plt.ylabel("Empirical accuracy")
    plt.title(f"{title}\nECE={ece:.4f}")
    plt.tight_layout()
    plt.savefig(output_path, dpi=FIG_DPI)
    plt.close()

    return ece


def plot_metrics_barplot(metrics_df: pd.DataFrame, output_path: Path) -> None:
    """Create a grouped bar plot comparing the key test metrics."""
    ensure_dir(RESULTS_DIR)

    ordered_model_names = sorted(metrics_df["model_name"].tolist(), key=model_sort_key)
    ordered_labels = [model_display_name(name) for name in ordered_model_names]

    plot_df = metrics_df.melt(
        id_vars=["model_name"],
        value_vars=["accuracy", "macro_precision", "macro_recall", "macro_f1"],
        var_name="metric",
        value_name="value",
    )
    plot_df["model"] = pd.Categorical(
        plot_df["model_name"].map(model_display_name),
        categories=ordered_labels,
        ordered=True,
    )

    plt.figure(figsize=(10, 6))
    sns.barplot(data=plot_df, x="model", y="value", hue="metric")
    plt.ylim(0, 1)
    plt.xlabel("Model")
    plt.ylabel("Score")
    plt.title("Test Set Performance Comparison")
    plt.tight_layout()
    plt.savefig(output_path, dpi=FIG_DPI)
    plt.close()


def _label_to_index_mapping(labels: list[str]) -> dict[str, int]:
    """Map original labels to integer indices in a stable order."""
    return {label: index for index, label in enumerate(labels)}


def evaluate_single_model(
    model: BaseEstimator,
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    labels: list[str],
) -> tuple[TestMetrics, pd.DataFrame]:
    """Fit one model, evaluate it, and write its per-model artifacts."""
    ensure_dir(RESULTS_DIR)

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    accuracy, macro_precision, macro_recall, macro_f1 = _macro_metrics(
        y_test, predictions
    )

    per_class_df = per_class_metrics_df(y_test, predictions, labels=labels)
    per_class_path = RESULTS_DIR / f"per_class_metrics_{model_name}.csv"
    per_class_df.to_csv(per_class_path, index=False)

    display_name = model_display_name(model_name)

    confusion = confusion_matrix(y_test, predictions, labels=labels)
    plot_confusion_matrix(
        confusion=confusion,
        labels=labels,
        title=f"Confusion Matrix - {display_name}",
        output_path=RESULTS_DIR / f"confusion_matrix_{model_name}.png",
    )

    require(
        hasattr(model, "predict_proba"),
        f"Model `{model_name}` must support predict_proba().",
    )
    probabilities = model.predict_proba(X_test)

    label_to_idx = _label_to_index_mapping(labels)
    y_test_idx = np.array([label_to_idx[label] for label in y_test], dtype=int)

    ece = plot_calibration_curve(
        y_true_idx=y_test_idx,
        probabilities=probabilities,
        title=f"Calibration Curve - {display_name}",
        output_path=RESULTS_DIR / f"calibration_curve_{model_name}.png",
    )

    return (
        TestMetrics(
            model_name=model_name,
            accuracy=accuracy,
            macro_precision=macro_precision,
            macro_recall=macro_recall,
            macro_f1=macro_f1,
            ece=ece,
        ),
        per_class_df,
    )


def run_cross_validation(
    models: dict[str, BaseEstimator],
    X_train: np.ndarray,
    y_train: np.ndarray,
) -> list[CVMetrics]:
    """Run stratified cross-validation on the training split only."""
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "accuracy": "accuracy",
        "macro_precision": "precision_macro",
        "macro_recall": "recall_macro",
        "macro_f1": "f1_macro",
    }

    output: list[CVMetrics] = []
    for model_name, model in models.items():
        results = cross_validate(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
            return_train_score=False,
        )

        output.append(
            CVMetrics(
                model_name=model_name,
                accuracy_mean=float(np.mean(results["test_accuracy"])),
                accuracy_std=float(np.std(results["test_accuracy"], ddof=0)),
                macro_precision_mean=float(np.mean(results["test_macro_precision"])),
                macro_precision_std=float(
                    np.std(results["test_macro_precision"], ddof=0)
                ),
                macro_recall_mean=float(np.mean(results["test_macro_recall"])),
                macro_recall_std=float(np.std(results["test_macro_recall"], ddof=0)),
                macro_f1_mean=float(np.mean(results["test_macro_f1"])),
                macro_f1_std=float(np.std(results["test_macro_f1"], ddof=0)),
            )
        )

    return output


def run_full_evaluation(
    models: dict[str, BaseEstimator],
    features: np.ndarray,
    labels: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame]]:
    """Run the full benchmark and write all report-ready artifacts."""
    ensure_dir(RESULTS_DIR)

    print_section("SPLITTING DATA")
    X_train, X_test, y_train, y_test = split_data(features, labels)

    label_order = sorted(np.unique(labels).astype(str).tolist(), key=str)
    log(
        (
            f"Train size: {X_train.shape[0]} | Test size: {X_test.shape[0]} | "
            f"Classes: {len(label_order)}"
        ),
        level=LogStyle.info,
    )

    print_section("TEST SET EVALUATION")
    test_metrics_rows: list[dict[str, float | str]] = []
    per_class_tables: dict[str, pd.DataFrame] = {}

    for model_name in sorted(models, key=model_sort_key):
        log(f"Evaluating model: {model_display_name(model_name)}", level=LogStyle.info)
        test_metrics, per_class_df = evaluate_single_model(
            model=models[model_name],
            model_name=model_name,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            labels=label_order,
        )
        per_class_tables[model_name] = per_class_df
        test_metrics_rows.append(asdict(test_metrics))
        log(
            (
                f"{model_display_name(model_name)}: "
                f"acc={test_metrics.accuracy:.4f} "
                f"macroF1={test_metrics.macro_f1:.4f} "
                f"ece={test_metrics.ece:.4f}"
            ),
            level=LogStyle.success,
        )

    metrics_test_df = pd.DataFrame(test_metrics_rows).sort_values(
        "model_name",
        key=lambda column: column.map(model_sort_key),
    )
    metrics_test_df.to_csv(RESULTS_DIR / "metrics_test.csv", index=False)

    plot_metrics_barplot(
        metrics_df=metrics_test_df[
            ["model_name", "accuracy", "macro_precision", "macro_recall", "macro_f1"]
        ],
        output_path=RESULTS_DIR / "metrics_barplot.png",
    )

    print_section("CROSS-VALIDATION (TRAIN ONLY)")
    cv_metrics = run_cross_validation(models=models, X_train=X_train, y_train=y_train)
    metrics_cv_df = pd.DataFrame(asdict(item) for item in cv_metrics).sort_values(
        "model_name",
        key=lambda column: column.map(model_sort_key),
    )
    metrics_cv_df.to_csv(RESULTS_DIR / "metrics_cv.csv", index=False)

    return (
        metrics_test_df.reset_index(drop=True),
        metrics_cv_df.reset_index(drop=True),
        per_class_tables,
    )
