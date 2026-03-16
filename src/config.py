"""
config.py

Global configuration for the Protein Secondary Structure
Machine Learning Benchmarking Project.
"""

from pathlib import Path

# =========================
# Project Paths
# =========================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
PAPER_ASSETS_DIR = PROJECT_ROOT / "paper_assets"

DATA_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)
PAPER_ASSETS_DIR.mkdir(exist_ok=True)

# =========================
# Reproducibility
# =========================

RANDOM_STATE = 42

# =========================
# Dataset Info (UCI Protein)
# =========================

DATASET_NAME = "UCI Protein Secondary Structure Data"

UCI_BASE_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/protein/"
)

DATASET_ZIP_NAME = "protein.zip"
DATASET_ZIP_PATH = DATA_DIR / DATASET_ZIP_NAME

DATASET_DATA_FILE = "secondary-structure.data"
DATASET_DATA_PATH = DATA_DIR / DATASET_DATA_FILE

# =========================
# Split & CV Settings
# =========================

TEST_SIZE = 0.30
CV_FOLDS = 5

# =========================
# Calibration
# =========================

CALIBRATION_BINS = 10

# =========================
# Plotting
# =========================

FIG_DPI = 300
CONFUSION_MATRIX_CMAP = "Blues"

# =========================
# Model Names
# =========================

MODEL_RANDOM_FOREST = "random_forest"
MODEL_LINEAR_SVM = "linear_svm"
MODEL_GAUSSIAN_NB = "gaussian_nb"

ALL_MODEL_NAMES = [
    MODEL_RANDOM_FOREST,
    MODEL_LINEAR_SVM,
    MODEL_GAUSSIAN_NB,
]
