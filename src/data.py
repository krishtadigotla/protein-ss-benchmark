"""Dataset download, extraction, parsing, and integrity helpers."""

from __future__ import annotations

import urllib.request
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    DATA_DIR,
    DATASET_DATA_PATH,
    DATASET_DOWNLOAD_URL,
    DATASET_DOI_URL,
    DATASET_NAME,
    DATASET_PAGE_URL,
    DATASET_ZIP_NAME,
    DATASET_ZIP_PATH,
)
from src.utils import (
    LogStyle,
    ensure_dir,
    log,
    path_exists_and_nonempty,
    print_section,
    require,
)

AMINO_ACID_THREE_TO_ONE = {
    "ALA": "A",
    "CYS": "C",
    "ASP": "D",
    "GLU": "E",
    "PHE": "F",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LYS": "K",
    "LEU": "L",
    "MET": "M",
    "ASN": "N",
    "PRO": "P",
    "GLN": "Q",
    "ARG": "R",
    "SER": "S",
    "THR": "T",
    "VAL": "V",
    "TRP": "W",
    "TYR": "Y",
    "ASX": "B",
    "GLX": "Z",
    "UNK": "X",
    "SEC": "U",
    "PYL": "O",
}
CANONICAL_AMINO_ACIDS = set("ACDEFGHIKLMNPQRSTVWY")
EXTENDED_AMINO_ACIDS = {"B", "Z", "X", "U", "O"}
PADDING_TOKEN = "PAD"


@dataclass(frozen=True)
class DatasetInfo:
    """Metadata used for reporting and validation."""

    name: str
    source_url: str
    doi_url: str
    download_url: str
    data_path: Path
    n_samples: int
    n_features: int
    class_labels: list[str]
    class_counts: dict[str, int]
    class_proportions: dict[str, float]
    has_missing_values: bool


def _download_file(url: str, destination: Path, timeout: int = 30) -> None:
    """Download a file and save it to disk."""
    ensure_dir(destination.parent)
    log(f"Downloading dataset from: {url}", level=LogStyle.info)
    with urllib.request.urlopen(url, timeout=timeout) as response:
        destination.write_bytes(response.read())
    log(
        f"Saved: {destination} ({destination.stat().st_size} bytes)",
        level=LogStyle.success,
    )


def download_and_prepare_dataset(force_redownload: bool = False) -> Path:
    """Ensure the UCI dataset archive is downloaded and extracted."""
    ensure_dir(DATA_DIR)

    if path_exists_and_nonempty(DATASET_DATA_PATH) and not force_redownload:
        log(f"Dataset already present: {DATASET_DATA_PATH}", level=LogStyle.info)
        return DATASET_DATA_PATH

    if force_redownload and DATASET_ZIP_PATH.exists():
        log(f"Removing existing archive: {DATASET_ZIP_PATH}", level=LogStyle.warn)
        DATASET_ZIP_PATH.unlink(missing_ok=True)

    download_url = DATASET_DOWNLOAD_URL
    if not path_exists_and_nonempty(DATASET_ZIP_PATH):
        try:
            _download_file(download_url, DATASET_ZIP_PATH)
        except Exception as exc:  # pragma: no cover - depends on network/runtime
            print_section("MANUAL DOWNLOAD REQUIRED")
            log(
                "Automatic download failed. Download the archive manually and place "
                f"`{DATASET_ZIP_NAME}` in `{DATA_DIR}`.",
                level=LogStyle.error,
            )
            log(f"Download URL: {download_url}", level=LogStyle.info)
            raise RuntimeError("Dataset download failed.") from exc

    print_section("EXTRACTING DATASET")
    require(
        path_exists_and_nonempty(DATASET_ZIP_PATH),
        f"Expected dataset archive at {DATASET_ZIP_PATH}",
    )

    with zipfile.ZipFile(DATASET_ZIP_PATH, "r") as archive:
        log(
            f"Zip contains {len(archive.namelist())} files. Extracting to {DATA_DIR}.",
            level=LogStyle.info,
        )
        archive.extractall(DATA_DIR)

    require(
        path_exists_and_nonempty(DATASET_DATA_PATH),
        f"Extraction finished but missing {DATASET_DATA_PATH}",
    )
    log(f"Dataset ready: {DATASET_DATA_PATH}", level=LogStyle.success)
    return DATASET_DATA_PATH


def _normalize_residue_token(token: str) -> str | None:
    """Normalize one- or three-letter amino acid tokens to a single letter."""
    value = token.strip().upper()
    if not value:
        return None

    if len(value) == 1:
        if value in CANONICAL_AMINO_ACIDS or value in EXTENDED_AMINO_ACIDS:
            return value
        return None

    if len(value) == 3 and value.isalpha():
        return AMINO_ACID_THREE_TO_ONE.get(value)

    return None


def _is_structure_label(token: str) -> bool:
    """Return True when a token looks like a single residue label."""
    value = token.strip()
    return len(value) == 1 and value.isprintable()


def _should_skip_line(line: str) -> bool:
    """Skip obvious headers and metadata in the raw UCI files."""
    value = line.strip()
    if not value:
        return False

    lowered = value.lower()
    return (
        lowered.startswith("(")
        or lowered.startswith("received:")
        or lowered.startswith("date:")
        or lowered.startswith("from:")
        or lowered.startswith("message-")
        or lowered.startswith("to:")
        or lowered.startswith("subject:")
        or lowered.startswith("sender:")
        or "protein folding data" in lowered
        or value.startswith("a.out")
    )


def load_dataset(
    data_path: Path | None = None,
    window: int = 2,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Parse the dataset and create sliding-window one-hot features."""
    preferred_path = DATA_DIR / "folding-nicer-format.data"
    if data_path is None:
        data_path = (
            preferred_path
            if path_exists_and_nonempty(preferred_path)
            else DATASET_DATA_PATH
        )

    require(path_exists_and_nonempty(data_path), f"Dataset file missing: {data_path}")

    sequences_residues: list[list[str]] = []
    sequences_labels: list[list[str]] = []
    current_residues: list[str] = []
    current_labels: list[str] = []

    def flush_sequence() -> None:
        nonlocal current_residues, current_labels
        if current_residues:
            sequences_residues.append(current_residues)
            sequences_labels.append(current_labels)
        current_residues = []
        current_labels = []

    with data_path.open("r", encoding="utf-8", errors="ignore") as handle:
        for raw_line in handle:
            stripped = raw_line.strip()
            if not stripped or stripped == "<":
                flush_sequence()
                continue

            if _should_skip_line(stripped):
                continue

            parts = stripped.split()
            if len(parts) == 2:
                residue_token, label = parts
            elif len(parts) == 4:
                residue_token, label = parts[0], parts[1]
            else:
                continue

            residue = _normalize_residue_token(residue_token)
            if residue is None or not _is_structure_label(label):
                continue

            current_residues.append(residue)
            current_labels.append(label)

    flush_sequence()

    require(sequences_residues, "No sequences were parsed from the dataset file.")

    vocab = [PADDING_TOKEN, *sorted(CANONICAL_AMINO_ACIDS | EXTENDED_AMINO_ACIDS)]
    vocab_index = {token: index for index, token in enumerate(vocab)}
    vocab_size = len(vocab)
    feature_count = (2 * window + 1) * vocab_size

    feature_rows: list[np.ndarray] = []
    label_rows: list[str] = []

    for residue_sequence, label_sequence in zip(
        sequences_residues,
        sequences_labels,
        strict=True,
    ):
        sequence_length = len(residue_sequence)
        for index in range(sequence_length):
            row = np.zeros(feature_count, dtype=np.float32)
            for offset_position, residue_index in enumerate(
                range(index - window, index + window + 1)
            ):
                residue = (
                    PADDING_TOKEN
                    if residue_index < 0 or residue_index >= sequence_length
                    else residue_sequence[residue_index]
                )
                vocab_position = vocab_index.get(residue, vocab_index[PADDING_TOKEN])
                row[offset_position * vocab_size + vocab_position] = 1.0

            feature_rows.append(row)
            label_rows.append(label_sequence[index])

    features = np.vstack(feature_rows).astype(np.float32)
    labels = np.array(label_rows, dtype=str)

    dataset_frame = pd.DataFrame(features)
    dataset_frame["label"] = labels
    return features, labels, dataset_frame


def build_dataset_info(dataset_frame: pd.DataFrame, data_path: Path) -> DatasetInfo:
    """Create report metadata from the parsed dataset."""
    require(
        "label" in dataset_frame.columns, "Expected a `label` column in the dataset."
    )

    feature_frame = dataset_frame.drop(columns="label")
    n_samples = int(dataset_frame.shape[0])
    n_features = int(feature_frame.shape[1])

    class_labels = sorted(dataset_frame["label"].astype(str).unique().tolist(), key=str)
    class_counts = {
        label: int((dataset_frame["label"].astype(str) == label).sum())
        for label in class_labels
    }
    class_proportions = {
        label: count / float(n_samples) for label, count in class_counts.items()
    }

    return DatasetInfo(
        name=DATASET_NAME,
        source_url=DATASET_PAGE_URL,
        doi_url=DATASET_DOI_URL,
        download_url=DATASET_DOWNLOAD_URL,
        data_path=data_path,
        n_samples=n_samples,
        n_features=n_features,
        class_labels=class_labels,
        class_counts=class_counts,
        class_proportions=class_proportions,
        has_missing_values=bool(feature_frame.isna().values.any()),
    )


def print_integrity_report(info: DatasetInfo) -> None:
    """Log dataset metadata in a compact, human-readable format."""
    print_section("DATASET INTEGRITY CHECK")
    log(f"Dataset: {info.name}", level=LogStyle.info)
    log(f"Source:   {info.source_url}", level=LogStyle.info)
    log(f"DOI:      {info.doi_url}", level=LogStyle.info)
    log(f"Download: {info.download_url}", level=LogStyle.info)
    log(f"Local:    {info.data_path}", level=LogStyle.info)
    log(f"Samples:  {info.n_samples}", level=LogStyle.info)
    log(f"Features: {info.n_features}", level=LogStyle.info)
    log(f"Classes: {len(info.class_labels)}", level=LogStyle.info)
    log(
        f"Missing values in features: {info.has_missing_values}",
        level=LogStyle.info,
    )
    log("Class distribution (count, %):", level=LogStyle.info)

    for label in info.class_labels:
        count = info.class_counts[label]
        percent = info.class_proportions[label] * 100.0
        log(f"  - {label}: {count} ({percent:.2f}%)", level=LogStyle.info)


def prepare_and_load_dataset(
    force_redownload: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """Download, parse, validate, and summarize the dataset."""
    download_and_prepare_dataset(force_redownload=force_redownload)

    preferred_path = DATA_DIR / "folding-nicer-format.data"
    data_path = (
        preferred_path
        if path_exists_and_nonempty(preferred_path)
        else DATASET_DATA_PATH
    )

    features, labels, dataset_frame = load_dataset(data_path=data_path)
    dataset_info = build_dataset_info(dataset_frame, data_path=data_path)
    print_integrity_report(dataset_info)

    require(
        not dataset_info.has_missing_values,
        "Parsed features unexpectedly contain missing values.",
    )

    metadata = asdict(dataset_info)
    metadata["data_path"] = str(dataset_info.data_path)
    return features, labels, metadata
