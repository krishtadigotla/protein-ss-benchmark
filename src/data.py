"""
data.py

Dataset download, extraction, parsing, and integrity checks for the
UCI Protein Secondary Structure dataset.

Robust behavior:
- Download protein.zip (manual fallback if SSL / URL issues)
- Extract into data/
- Parse dataset even if file begins with email-style header text
- Return X, y, and a meta dict (what main.py expects)

Notes:
- UCI "secondary-structure.data" may include non-data header lines (mail metadata)
- Data rows contain 11 numeric features + 1 label (label may be numeric or string)
"""

from __future__ import annotations

import re
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple, List

import numpy as np
import pandas as pd

from src.config import (
    DATA_DIR,
    DATASET_DATA_FILE,
    DATASET_DATA_PATH,
    DATASET_NAME,
    DATASET_ZIP_NAME,
    DATASET_ZIP_PATH,
    UCI_BASE_URL,
)
from src.utils import (
    LogStyle,
    ensure_dir,
    log,
    path_exists_and_nonempty,
    print_section,
    require,
)

# -------------------------
# Data containers
# -------------------------

@dataclass(frozen=True)
class DatasetInfo:
    name: str
    source_url: str
    data_path: Path
    n_samples: int
    n_features: int
    n_classes: int
    class_counts: Dict[str, int]
    class_proportions: Dict[str, float]
    has_missing_values: bool


# -------------------------
# Download / extract
# -------------------------

def _download_file(url: str, dest_path: Path, timeout: int = 30) -> None:
    ensure_dir(dest_path.parent)
    log(f"Downloading dataset from: {url}", level=LogStyle.info)
    with urllib.request.urlopen(url, timeout=timeout) as response:
        data = response.read()
    dest_path.write_bytes(data)
    log(f"Saved: {dest_path} ({dest_path.stat().st_size} bytes)", level=LogStyle.success)


def download_and_prepare_dataset(force_redownload: bool = False) -> Path:
    """
    Ensure protein.zip is present and extracted into data/.
    Returns path to secondary-structure.data
    """
    ensure_dir(DATA_DIR)

    data_url = f"{UCI_BASE_URL}{DATASET_ZIP_NAME}"

    # If dataset already extracted and non-empty, we can skip
    if path_exists_and_nonempty(DATASET_DATA_PATH) and not force_redownload:
        log(f"Dataset already present: {DATASET_DATA_PATH}. Skipping download.", level=LogStyle.info)
        return DATASET_DATA_PATH

    # Redownload if forced
    if force_redownload and DATASET_ZIP_PATH.exists():
        log(f"force_redownload=True, removing existing zip: {DATASET_ZIP_PATH}", level=LogStyle.warn)
        try:
            DATASET_ZIP_PATH.unlink()
        except Exception:
            pass

    # Download zip if missing
    if not path_exists_and_nonempty(DATASET_ZIP_PATH):
        try:
            _download_file(data_url, DATASET_ZIP_PATH)
        except Exception as e:
            print_section("MANUAL DOWNLOAD REQUIRED")
            log("Automatic download failed (SSL/URL/UCI blocking can cause this).", level=LogStyle.error)
            log(f"Error: {repr(e)}", level=LogStyle.error)
            log("Please download the dataset manually:", level=LogStyle.info)
            log(f"1) Open: {UCI_BASE_URL}", level=LogStyle.info)
            log(f"2) Download: {DATASET_ZIP_NAME}", level=LogStyle.info)
            log(f"3) Place it here: {DATASET_ZIP_PATH}", level=LogStyle.info)
            log(f"4) Or extract and place `{DATASET_DATA_FILE}` here: {DATASET_DATA_PATH}", level=LogStyle.info)
            raise RuntimeError("Dataset download failed. Follow manual instructions above and rerun.")

    # Extract
    print_section("EXTRACTING DATASET")
    require(path_exists_and_nonempty(DATASET_ZIP_PATH), f"Expected dataset zip missing/empty: {DATASET_ZIP_PATH}")

    with zipfile.ZipFile(DATASET_ZIP_PATH, "r") as zf:
        members = zf.namelist()
        log(f"Zip contains {len(members)} files. Extracting to {DATA_DIR} ...", level=LogStyle.info)
        zf.extractall(DATA_DIR)

    require(path_exists_and_nonempty(DATASET_DATA_PATH), f"Extraction finished but missing: {DATASET_DATA_PATH}")
    log(f"Dataset ready: {DATASET_DATA_PATH}", level=LogStyle.success)
    return DATASET_DATA_PATH


# -------------------------
# Parsing
# -------------------------

_NUM_RE = re.compile(r"[-+]?\d*\.\d+|[-+]?\d+")

def _looks_like_header(line: str) -> bool:
    """
    Skip obvious email/meta/header lines.
    """
    s = line.strip()
    if not s:
        return True
    prefixes = (
        "(", "received:", "date:", "from:", "subject:", "to:", "message", "return-path:",
        "mime-version:", "content-type:", "content-transfer-encoding:", "id ", "reply-to:",
    )
    sl = s.lower()
    if sl.startswith(prefixes):
        return True
    # many header lines contain colon separators
    if ":" in s and not any(ch.isdigit() for ch in s.split(":", 1)[0]):
        return True
    return False


def load_dataset(
    data_path: Optional[Path] = None,
    window: int = 2,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Parse UCI Protein Folding/Secondary Structure files that are NOT numeric tables.
    We extract (residue, label) pairs, then featurize each residue with a sliding-window
    one-hot encoding.

    Supported row formats:
      - folding-nicer-format.data: 2 cols  -> "G _"
      - secondary-structure.data:  4 cols  -> "GLY _ 1 0.03" (we use first two cols)

    Sequence boundaries:
      - '<' lines and blank lines delimit sequences.
    """
    # Prefer the cleaner 2-col file if present
    folding_path = DATA_DIR / "folding-nicer-format.data"
    if data_path is None:
        data_path = folding_path if folding_path.exists() else DATASET_DATA_PATH

    require(path_exists_and_nonempty(data_path), f"Dataset file missing/empty: {data_path}")

    aa3_to_aa1 = {
        "ALA":"A","CYS":"C","ASP":"D","GLU":"E","PHE":"F","GLY":"G","HIS":"H","ILE":"I","LYS":"K","LEU":"L",
        "MET":"M","ASN":"N","PRO":"P","GLN":"Q","ARG":"R","SER":"S","THR":"T","VAL":"V","TRP":"W","TYR":"Y",
        # common/ambiguous
        "ASX":"B","GLX":"Z","UNK":"X","SEC":"U","PYL":"O",
    }
    AA = set(list("ACDEFGHIKLMNPQRSTVWY"))
    EXTRA = set(["B", "Z", "X", "U", "O"])
    PAD = "PAD"

    def norm_res(tok: str) -> Optional[str]:
        t = tok.strip().upper()
        if not t:
            return None
        if len(t) == 1:
            if (t in AA) or (t in EXTRA):
                return t
            return None
        if len(t) == 3 and t.isalpha():
            return aa3_to_aa1.get(t, None)
        return None

    def is_label(tok: str) -> bool:
        t = tok.strip()
        return len(t) == 1 and t.isprintable()

    # Collect sequences
    sequences_res: list[list[str]] = []
    sequences_lab: list[list[str]] = []
    cur_res: list[str] = []
    cur_lab: list[str] = []

    def flush():
        nonlocal cur_res, cur_lab
        if cur_res:
            sequences_res.append(cur_res)
            sequences_lab.append(cur_lab)
        cur_res, cur_lab = [], []

    with open(data_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s:
                flush()
                continue
            if s == "<":
                flush()
                continue

            # Skip obvious email header metadata / titles
            low = s.lower()
            if low.startswith("(") or low.startswith("received:") or low.startswith("date:") or low.startswith("from:"):
                continue
            if low.startswith("message-") or low.startswith("to:") or low.startswith("subject:") or low.startswith("sender:"):
                continue
            if "protein folding data" in low:
                continue
            if s.startswith("a.out"):
                continue

            parts = s.split()
            if len(parts) == 2:
                r_raw, lab = parts
            elif len(parts) == 4:
                # e.g. "GLY _ 1 0.03" -> take first two
                r_raw, lab = parts[0], parts[1]
            else:
                continue

            r = norm_res(r_raw)
            if r is None:
                continue
            if not is_label(lab):
                continue

            cur_res.append(r)
            cur_lab.append(lab)

    flush()

    require(len(sequences_res) > 0, "No sequences parsed. File format unexpected.")
    total_positions = sum(len(x) for x in sequences_res)
    require(total_positions > 0, "Parsed sequences are empty.")

    # One-hot window featurization
    vocab = [PAD] + sorted(list(AA | EXTRA))
    vocab_index = {a: i for i, a in enumerate(vocab)}
    V = len(vocab)
    W = int(window)
    feat_dim = (2 * W + 1) * V

    X_rows: list[np.ndarray] = []
    y_rows: list[str] = []

    for res_seq, lab_seq in zip(sequences_res, sequences_lab):
        n = len(res_seq)
        for i in range(n):
            x = np.zeros((feat_dim,), dtype=np.float32)
            for k, j in enumerate(range(i - W, i + W + 1)):
                tok = PAD if (j < 0 or j >= n) else res_seq[j]
                idx = vocab_index.get(tok, vocab_index[PAD])
                x[k * V + idx] = 1.0
            X_rows.append(x)
            y_rows.append(str(lab_seq[i]))

    X = np.vstack(X_rows).astype(np.float32)
    y = np.array(y_rows, dtype=str)

    df = pd.DataFrame(X)
    df["label"] = y
    return X, y, df


# -------------------------
# Integrity + meta
# -------------------------

def compute_dataset_info(df: pd.DataFrame) -> DatasetInfo:
    require("label" in df.columns, "DataFrame must include a 'label' column.")

    n_samples = int(df.shape[0])
    feature_cols = [c for c in df.columns if c != "label"]
    n_features = int(len(feature_cols))

    missing_count = int(df[feature_cols].isna().sum().sum())
    has_missing = missing_count > 0

    class_counts_series = df["label"].value_counts(dropna=False)
    class_counts = {str(k): int(v) for k, v in class_counts_series.items()}
    total = float(n_samples)
    class_props = {k: (v / total) for k, v in class_counts.items()}
    n_classes = int(len(class_counts_series))

    return DatasetInfo(
        name=DATASET_NAME,
        source_url=f"{UCI_BASE_URL}{DATASET_ZIP_NAME}",
        data_path=DATASET_DATA_PATH,
        n_samples=n_samples,
        n_features=n_features,
        n_classes=n_classes,
        class_counts=class_counts,
        class_proportions=class_props,
        has_missing_values=has_missing,
    )


def print_integrity_report(info: DatasetInfo) -> None:
    print_section("DATASET INTEGRITY CHECK")
    log(f"Dataset: {info.name}", level=LogStyle.info)
    log(f"Source:  {info.source_url}", level=LogStyle.info)
    log(f"Local:   {info.data_path}", level=LogStyle.info)
    log(f"Samples: {info.n_samples}", level=LogStyle.info)
    log(f"Features:{info.n_features}", level=LogStyle.info)
    log(f"Classes: {info.n_classes}", level=LogStyle.info)
    log(f"Missing values in features: {info.has_missing_values}", level=LogStyle.info)

    log("Class distribution (count, %):", level=LogStyle.info)
    for cls, cnt in info.class_counts.items():
        pct = 100.0 * info.class_proportions[cls]
        log(f"  - {cls}: {cnt} ({pct:.2f}%)", level=LogStyle.info)


def prepare_and_load_dataset(
    force_redownload: bool = False,
) -> Tuple[np.ndarray, np.ndarray, dict]:
    download_and_prepare_dataset(force_redownload=force_redownload)

    folding_path = DATA_DIR / "folding-nicer-format.data"
    data_path = folding_path if folding_path.exists() else DATASET_DATA_PATH

    X, y, df = load_dataset(data_path=data_path)

    labels, counts = np.unique(y, return_counts=True)
    class_counts = {str(l): int(c) for l, c in zip(labels, counts)}
    total = float(len(y))
    class_props = {k: v / total for k, v in class_counts.items()}

    meta = {
        "name": DATASET_NAME,
        "source_url": f"{UCI_BASE_URL}{DATASET_ZIP_NAME}",
        "data_path": str(data_path),
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "n_classes": int(len(labels)),
        "class_counts": class_counts,
        "class_proportions": class_props,
        "has_missing_values": bool(np.isnan(X).any()),
    }

    print_section("DATASET INTEGRITY CHECK")
    log(f"Dataset: {meta['name']}", level=LogStyle.info)
    log(f"Local:   {meta['data_path']}", level=LogStyle.info)
    log(f"Samples: {meta['n_samples']}", level=LogStyle.info)
    log(f"Features:{meta['n_features']}", level=LogStyle.info)
    log(f"Classes: {meta['n_classes']}", level=LogStyle.info)
    log(f"Missing values in features: {meta['has_missing_values']}", level=LogStyle.info)
    log("Class distribution (count, %):", level=LogStyle.info)
    for cls, cnt in meta["class_counts"].items():
        pct = 100.0 * meta["class_proportions"][cls]
        log(f"  - {cls}: {cnt} ({pct:.2f}%)", level=LogStyle.info)

    require(not meta["has_missing_values"], "Parsed features contain NaNs; loader bug.")
    return X, y, meta
