"""Run the Protein Secondary Structure benchmarking pipeline."""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.config import (
    DATASET_NAME,
    DATA_DIR,
    PROJECT_ROOT,
    RANDOM_STATE,
    RESULTS_DIR,
    model_display_name,
    model_sort_key,
)
from src.data import prepare_and_load_dataset
from src.evaluate import run_full_evaluation
from src.models import build_models, get_model_configs
from src.report import generate_results_summary
from src.utils import LogStyle, ensure_dirs, log, print_section


def _log_dataset_summary(X: Any, y: Any, dataset_meta: dict[str, Any]) -> None:
    """Log a small dataset summary once the loader succeeds."""
    n_samples = dataset_meta.get("n_samples", getattr(X, "shape", [None])[0])
    n_features = dataset_meta.get("n_features", getattr(X, "shape", [None, None])[1])

    log(f"Loaded X shape: {getattr(X, 'shape', None)}", level=LogStyle.success)
    log(f"Loaded y shape: {getattr(y, 'shape', None)}", level=LogStyle.success)

    if n_samples is not None and n_features is not None:
        log(f"Samples: {n_samples} | Features: {n_features}", level=LogStyle.info)


def _log_test_summary(metrics_test_df: pd.DataFrame) -> None:
    """Log the key held-out test metrics in a predictable model order."""
    print_section("SUMMARY (TEST SET)")

    sorted_metrics = metrics_test_df.sort_values(
        "model_name",
        key=lambda column: column.map(model_sort_key),
    )

    for _, row in sorted_metrics.iterrows():
        log(
            (
                f"{model_display_name(row['model_name'])}: "
                f"acc={row['accuracy']:.4f} "
                f"macroP={row['macro_precision']:.4f} "
                f"macroR={row['macro_recall']:.4f} "
                f"macroF1={row['macro_f1']:.4f} "
                f"ece={row.get('ece', float('nan')):.4f}"
            ),
            level=LogStyle.success,
        )


def main() -> int:
    """Run the benchmark end to end."""
    ensure_dirs((DATA_DIR, RESULTS_DIR))

    print_section("PROJECT")
    log(f"Project root: {PROJECT_ROOT}", level=LogStyle.info)
    log(f"Dataset: {DATASET_NAME}", level=LogStyle.info)
    log(f"Random seed: {RANDOM_STATE}", level=LogStyle.info)

    print_section("DATASET: DOWNLOAD / LOAD")
    try:
        X, y, dataset_meta = prepare_and_load_dataset()
    except Exception as exc:  # pragma: no cover - exercised by runtime failures
        log(str(exc), level=LogStyle.error)
        log(
            "Dataset step failed. If auto-download failed, manually place the "
            "UCI files in data/ and rerun `py -3.13 main.py`.",
            level=LogStyle.error,
        )
        return 1

    _log_dataset_summary(X, y, dataset_meta)

    print_section("MODELS")
    models = build_models()
    display_names = [
        model_display_name(name) for name in sorted(models, key=model_sort_key)
    ]
    log(f"Built models: {', '.join(display_names)}", level=LogStyle.success)

    print_section("EVALUATION: TEST + CV + PLOTS")
    metrics_test_df, metrics_cv_df, _ = run_full_evaluation(models, X, y)
    _log_test_summary(metrics_test_df)

    print_section("REPORT GENERATION")
    generate_results_summary(
        metrics_test_df=metrics_test_df,
        metrics_cv_df=metrics_cv_df,
        dataset_meta=dataset_meta,
        model_configs=get_model_configs(),
    )

    print_section("DONE")
    log(f"Results saved in: {RESULTS_DIR}", level=LogStyle.success)
    log(
        f"Markdown summary: {PROJECT_ROOT / 'results_summary.md'}",
        level=LogStyle.success,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
