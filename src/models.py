"""Model builders and shared model configuration metadata."""

from __future__ import annotations

from typing import Any

from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.config import (
    MODEL_DISPLAY_NAMES,
    MODEL_GAUSSIAN_NB,
    MODEL_LINEAR_SVM,
    MODEL_RANDOM_FOREST,
    RANDOM_STATE,
)

RANDOM_FOREST_PARAMS = {
    "n_estimators": 100,
    "max_depth": 15,
    "min_samples_split": 5,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}

LINEAR_SVM_PARAMS = {
    "kernel": "linear",
    "C": 1.0,
    "probability": True,
    "random_state": RANDOM_STATE,
}


def build_models() -> dict[str, BaseEstimator]:
    """Build and return the full model set used in the benchmark."""
    return {
        MODEL_RANDOM_FOREST: RandomForestClassifier(**RANDOM_FOREST_PARAMS),
        MODEL_LINEAR_SVM: Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("classifier", SVC(**LINEAR_SVM_PARAMS)),
            ]
        ),
        MODEL_GAUSSIAN_NB: GaussianNB(),
    }


def get_model_display_names() -> dict[str, str]:
    """Return the shared human-readable labels for each model key."""
    return dict(MODEL_DISPLAY_NAMES)


def get_model_configs() -> dict[str, dict[str, Any]]:
    """Return paper-friendly model configuration metadata."""
    return {
        MODEL_RANDOM_FOREST: {
            "display_name": MODEL_DISPLAY_NAMES[MODEL_RANDOM_FOREST],
            "params": dict(RANDOM_FOREST_PARAMS),
        },
        MODEL_LINEAR_SVM: {
            "display_name": MODEL_DISPLAY_NAMES[MODEL_LINEAR_SVM],
            "params": {
                "scaler": "StandardScaler",
                "classifier": dict(LINEAR_SVM_PARAMS),
            },
        },
        MODEL_GAUSSIAN_NB: {
            "display_name": MODEL_DISPLAY_NAMES[MODEL_GAUSSIAN_NB],
            "params": {"variant": "default"},
        },
    }
