"""
main.py

Entrypoint for the Protein Secondary Structure benchmarking pipeline.

Run:
    python main.py

What it does:
- Ensures folders exist (data/, results/, paper_assets/)
- Downloads + extracts the UCI Protein dataset (with a manual fallback)
- Loads dataset -> X, y (+ metadata)
- Runs stratified train/test evaluation + plots + CSV outputs
- Runs 5-fold stratified CV on training split
- Generates results_summary.md
- Copies key outputs into paper_assets/ (PNGs + CSVs + LaTeX tables)

This file is intentionally thin: almost all logic lives in src/.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import pandas as pd

from src.config import (
    PROJECT_ROOT,
    DATA_DIR,
    RESULTS_DIR,
    PAPER_ASSETS_DIR,
    DATASET_NAME,
    RANDOM_STATE,
)
from src.utils import ensure_dir, log, print_section, LogStyle
from src import data as data_mod
from src import models as models_mod
from src import evaluate as eval_mod
from src import report as report_mod


def _safe_call(obj: Any, fn_name: str, *args: Any, **kwargs: Any) -> Any:
    """
    Call a function if it exists, otherwise raise a clear error.

    This helps keep main.py robust if you slightly rename helper functions later.
    """
    fn = getattr(obj, fn_name, None)
    if fn is None or not callable(fn):
        raise AttributeError(
            f"Expected function '{fn_name}()' to exist in module '{obj.__name__}'. "
            f"Please ensure your file defines it."
        )
    return fn(*args, **kwargs)


def _load_dataset() -> Tuple[Any, Any, Dict[str, Any]]:
    """
    Load dataset using src/data.py.

    Returns:
        X, y, meta dict

    meta should include (best effort):
        - n_samples, n_features
        - class_labels (ordered)
        - class_counts_df (label/count/percent)
        - missing_values_summary (optional)
        - raw_path (optional)
    """
    # Prefer a single high-level function if present.
    if hasattr(data_mod, "prepare_and_load_dataset"):
        return _safe_call(data_mod, "prepare_and_load_dataset")

    # Otherwise do it step-by-step using conventional function names.
    if hasattr(data_mod, "ensure_dataset"):
        _safe_call(data_mod, "ensure_dataset")
    elif hasattr(data_mod, "download_dataset") or hasattr(data_mod, "download_and_extract_dataset"):
        # If your data.py uses different naming, adjust there; main.py supports the common pattern below.
        if hasattr(data_mod, "download_and_extract_dataset"):
            _safe_call(data_mod, "download_and_extract_dataset")
        else:
            _safe_call(data_mod, "download_dataset")
            if hasattr(data_mod, "extract_dataset"):
                _safe_call(data_mod, "extract_dataset")

    # Now load/parse
    if hasattr(data_mod, "load_dataset"):
        out = _safe_call(data_mod, "load_dataset")
        # allow either (X,y) or (X,y,meta)
        if isinstance(out, tuple) and len(out) == 3:
            return out
        if isinstance(out, tuple) and len(out) == 2:
            X, y = out
            meta = {}
            return X, y, meta
        raise RuntimeError("load_dataset() must return (X, y) or (X, y, meta).")

    raise RuntimeError(
        "Could not find a suitable dataset loader. "
        "Expected src/data.py to define either prepare_and_load_dataset() "
        "or load_dataset() (and optionally ensure_dataset())."
    )


def _build_models() -> Dict[str, Any]:
    """
    Build models using src/models.py.

    Expected:
        build_models() -> dict[str, estimator]
    """
    if hasattr(models_mod, "build_models"):
        return _safe_call(models_mod, "build_models")

    raise RuntimeError("Expected src/models.py to define build_models().")


def main() -> int:
    # -------------------------
    # Basic folder setup
    # -------------------------
    ensure_dir(DATA_DIR)
    ensure_dir(RESULTS_DIR)
    ensure_dir(PAPER_ASSETS_DIR)

    print_section("PROJECT")
    log(f"Project root: {PROJECT_ROOT}", level=LogStyle.info)
    log(f"Dataset: {DATASET_NAME}", level=LogStyle.info)
    log(f"Random seed: {RANDOM_STATE}", level=LogStyle.info)

    # -------------------------
    # Dataset
    # -------------------------
    print_section("DATASET: DOWNLOAD / LOAD")
    try:
        X, y, meta = _load_dataset()
    except Exception as e:
        log(str(e), level=LogStyle.error)
        log(
            "Dataset step failed. If auto-download failed, manually download from UCI and place the files in data/.\n"
            "Then re-run: python main.py",
            level=LogStyle.error,
        )
        return 1

    # Print some dataset basics (best effort)
    n_samples = meta.get("n_samples", getattr(X, "shape", [None])[0])
    n_features = meta.get("n_features", getattr(X, "shape", [None, None])[1])
    log(f"Loaded X shape: {getattr(X, 'shape', None)}", level=LogStyle.success)
    log(f"Loaded y shape: {getattr(y, 'shape', None)}", level=LogStyle.success)
    if n_samples is not None and n_features is not None:
        log(f"Samples: {n_samples} | Features: {n_features}", level=LogStyle.info)

    # If data.py provides a terminal summary helper, call it.
    if hasattr(data_mod, "print_dataset_integrity_report"):
        _safe_call(data_mod, "print_dataset_integrity_report", X, y, meta)

    # -------------------------
    # Models
    # -------------------------
    print_section("MODELS")
    models = _build_models()
    log(f"Built models: {', '.join(models.keys())}", level=LogStyle.success)

    # -------------------------
    # Evaluation
    # -------------------------
    print_section("EVALUATION: TEST + CV + PLOTS")
    if not hasattr(eval_mod, "run_full_evaluation"):
        log("Expected src/evaluate.py to define run_full_evaluation().", level=LogStyle.error)
        return 1

    metrics_test_df, metrics_cv_df, per_class_dfs = _safe_call(
        eval_mod, "run_full_evaluation", models, X, y
    )

    # Defensive save (in case evaluate.py didn't save for some reason)
    ensure_dir(RESULTS_DIR)
    metrics_test_path = RESULTS_DIR / "metrics_test.csv"
    metrics_cv_path = RESULTS_DIR / "metrics_cv.csv"
    if isinstance(metrics_test_df, pd.DataFrame) and not metrics_test_path.exists():
        metrics_test_df.to_csv(metrics_test_path, index=False)
    if isinstance(metrics_cv_df, pd.DataFrame) and not metrics_cv_path.exists():
        metrics_cv_df.to_csv(metrics_cv_path, index=False)

    # Concise terminal summary
    print_section("SUMMARY (TEST SET)")
    for _, row in metrics_test_df.iterrows():
        log(
            f"{row['model_name']}: "
            f"acc={row['accuracy']:.4f} "
            f"macroP={row['macro_precision']:.4f} "
            f"macroR={row['macro_recall']:.4f} "
            f"macroF1={row['macro_f1']:.4f} "
            f"ece={row.get('ece', float('nan')):.4f}",
            level=LogStyle.success,
        )

    # -------------------------
    # Report + paper assets
    # -------------------------
    print_section("REPORT GENERATION + PAPER ASSETS")
    if not hasattr(report_mod, "generate_results_summary"):
        log("Expected src/report.py to define generate_results_summary().", level=LogStyle.error)
        return 1

    # Build model config dict (best effort)
    model_configs: Dict[str, Dict[str, Any]] = {}
    if hasattr(models_mod, "get_model_configs"):
        model_configs = _safe_call(models_mod, "get_model_configs")
    else:
        # Fallback: try to extract estimator params safely (may be large; report.py can truncate)
        for name, m in models.items():
            try:
                model_configs[name] = {"params": m.get_params()}
            except Exception:
                model_configs[name] = {"params": "unavailable"}

    _safe_call(
        report_mod,
        "generate_results_summary",
        metrics_test_df=metrics_test_df,
        metrics_cv_df=metrics_cv_df,
        dataset_meta=meta,
        model_configs=model_configs,
    )

    # Export/copy assets for Overleaf
    if hasattr(report_mod, "export_paper_assets"):
        _safe_call(report_mod, "export_paper_assets")
    else:
        # Minimal fallback copy if your report.py doesn't implement it
        log(
            "export_paper_assets() not found in src/report.py. "
            "If you want automatic copying to paper_assets/, add that function.",
            level=LogStyle.warn,
        )

    # -------------------------
    # Done
    # -------------------------
    print_section("DONE")
    log(f"Results saved in: {RESULTS_DIR}", level=LogStyle.success)
    log(f"Paper-ready assets saved in: {PAPER_ASSETS_DIR}", level=LogStyle.success)
    log(f"Markdown summary: {PROJECT_ROOT / 'results_summary.md'}", level=LogStyle.success)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
