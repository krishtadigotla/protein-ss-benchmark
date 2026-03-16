"""Project-wide configuration constants and shared model metadata."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"

for path in (DATA_DIR, RESULTS_DIR):
    path.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

DATASET_NAME = "Protein Data"
DATASET_PAGE_URL = "https://archive.ics.uci.edu/dataset/154/protein+data"
DATASET_DOI_URL = "https://doi.org/10.24432/C5N88K"
DATASET_DOWNLOAD_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/protein/protein.zip"
)
DATASET_ZIP_NAME = "protein.zip"
DATASET_ZIP_PATH = DATA_DIR / DATASET_ZIP_NAME
DATASET_DATA_FILE = "secondary-structure.data"
DATASET_DATA_PATH = DATA_DIR / DATASET_DATA_FILE

TEST_SIZE = 0.30
CV_FOLDS = 5
CALIBRATION_BINS = 10

FIG_DPI = 300
CONFUSION_MATRIX_CMAP = "Blues"

MODEL_RANDOM_FOREST = "random_forest"
MODEL_LINEAR_SVM = "linear_svm"
MODEL_GAUSSIAN_NB = "gaussian_nb"

MODEL_DISPLAY_NAMES = {
    MODEL_RANDOM_FOREST: "Random Forest",
    MODEL_LINEAR_SVM: "Linear SVM",
    MODEL_GAUSSIAN_NB: "Gaussian Naive Bayes",
}

MODEL_ORDER = (
    MODEL_RANDOM_FOREST,
    MODEL_LINEAR_SVM,
    MODEL_GAUSSIAN_NB,
)

ALL_MODEL_NAMES = list(MODEL_ORDER)


def model_display_name(model_name: str) -> str:
    """Return a human-readable model name."""
    return MODEL_DISPLAY_NAMES.get(model_name, model_name)


def model_sort_key(model_name: str) -> int:
    """Return the canonical ordering used in plots and reports."""
    try:
        return MODEL_ORDER.index(model_name)
    except ValueError:
        return len(MODEL_ORDER)
