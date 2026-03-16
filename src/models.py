"""
models.py

Defines all machine learning models used in the Protein Secondary Structure
benchmarking study.

Models included:
1. Random Forest Classifier
2. Linear Support Vector Machine (with StandardScaler pipeline)
3. Gaussian Naive Bayes

This module ONLY constructs models.
Training, evaluation, calibration, and plotting are handled elsewhere.
"""

from typing import Dict

from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.config import (
    RANDOM_STATE,
    MODEL_RANDOM_FOREST,
    MODEL_LINEAR_SVM,
    MODEL_GAUSSIAN_NB,
)


def build_models() -> Dict[str, BaseEstimator]:
    """
    Build and return all benchmark models.

    Returns
    -------
    Dict[str, BaseEstimator]
        Dictionary mapping model name keys to sklearn estimators.

    Notes
    -----
    - SVM is wrapped in a Pipeline with StandardScaler to avoid data leakage.
    - probability=True is required for calibration curves.
    - RandomForest uses conservative hyperparameters for stability.
    """

    models: Dict[str, BaseEstimator] = {}

    # ---------------------------
    # Random Forest
    # ---------------------------
    models[MODEL_RANDOM_FOREST] = RandomForestClassifier(
        n_estimators=100,
        max_depth=15,
        min_samples_split=5,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    # ---------------------------
    # Linear SVM (scaled)
    # ---------------------------
    models[MODEL_LINEAR_SVM] = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                SVC(
                    kernel="linear",
                    C=1.0,
                    probability=True,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    # ---------------------------
    # Gaussian Naive Bayes
    # ---------------------------
    models[MODEL_GAUSSIAN_NB] = GaussianNB()

    return models


def get_model_display_names() -> Dict[str, str]:
    """
    Human-readable model names for plots and tables.

    Returns
    -------
    Dict[str, str]
        Mapping of internal model keys to display names.
    """
    return {
        MODEL_RANDOM_FOREST: "Random Forest",
        MODEL_LINEAR_SVM: "Linear SVM",
        MODEL_GAUSSIAN_NB: "Gaussian Naive Bayes",
    }
