"""
utils.py

Small, reusable utilities for the Protein Secondary Structure benchmarking project.

This module provides:
- Directory creation helpers
- Simple, consistent console logging
- Safe file copying (used for exporting paper assets)

No heavy dependencies; keep this lightweight.
"""

from __future__ import annotations

import shutil
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, Optional


@dataclass(frozen=True)
class LogStyle:
    """Simple log style markers."""

    info: str = "INFO"
    warn: str = "WARN"
    error: str = "ERROR"
    success: str = "OK"


def timestamp() -> str:
    """Return a human-readable timestamp for logging."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(message: str, level: str = "INFO", *, stream=None) -> None:
    """
    Print a consistent log message.

    Args:
        message: Message to print.
        level: Log level label (e.g., INFO, WARN, ERROR).
        stream: Output stream; defaults to stdout for INFO/OK and stderr for WARN/ERROR.
    """
    if stream is None:
        if level.upper() in {"WARN", "WARNING", "ERROR"}:
            stream = sys.stderr
        else:
            stream = sys.stdout

    print(f"[{timestamp()}] [{level.upper()}] {message}", file=stream)


def ensure_dir(path: Path) -> Path:
    """
    Ensure a directory exists.

    Args:
        path: Directory path.
    Returns:
        The same path (for chaining).
    """
    path.mkdir(parents=True, exist_ok=True)
    return path


def ensure_dirs(paths: Iterable[Path]) -> None:
    """Ensure multiple directories exist."""
    for p in paths:
        ensure_dir(p)


def path_exists_and_nonempty(path: Path) -> bool:
    """
    Check that a file exists and is non-empty.

    Args:
        path: File path.
    Returns:
        True if file exists and size > 0.
    """
    return path.exists() and path.is_file() and path.stat().st_size > 0


def copy_file(src: Path, dst: Path, *, overwrite: bool = True) -> Path:
    """
    Copy a file from src to dst.

    Args:
        src: Source file path.
        dst: Destination file path (can be a directory or full file path).
        overwrite: If False, raises FileExistsError when destination exists.
    Returns:
        Final destination path.
    """
    if not src.exists():
        raise FileNotFoundError(f"Source file does not exist: {src}")

    # If dst is a directory, copy into it using the same filename.
    if dst.exists() and dst.is_dir():
        dst = dst / src.name
    elif str(dst).endswith("/") or (not dst.suffix and not dst.exists()):
        # If user passed a "directory-like" path, treat as directory.
        ensure_dir(dst)
        dst = dst / src.name
    else:
        # dst is a file path; ensure parent exists.
        ensure_dir(dst.parent)

    if dst.exists() and not overwrite:
        raise FileExistsError(f"Destination already exists and overwrite=False: {dst}")

    shutil.copy2(src, dst)
    return dst


def copy_many(
    files: Iterable[Path], dest_dir: Path, *, overwrite: bool = True
) -> list[Path]:
    """
    Copy many files into a destination directory.

    Args:
        files: Iterable of file paths.
        dest_dir: Directory to copy files into.
        overwrite: Whether to overwrite existing files.
    Returns:
        List of destination paths.
    """
    ensure_dir(dest_dir)
    copied: list[Path] = []
    for f in files:
        if f is None:
            continue
        copied.append(copy_file(f, dest_dir, overwrite=overwrite))
    return copied


def safe_unlink(path: Path) -> None:
    """
    Delete a file if it exists.

    Args:
        path: File path
    """
    try:
        if path.exists() and path.is_file():
            path.unlink()
    except Exception as e:
        log(f"Could not delete file {path}: {e}", level="WARN")


def human_bytes(num_bytes: int) -> str:
    """Human-readable bytes (e.g., 1.2 MB)."""
    units = ["B", "KB", "MB", "GB", "TB"]
    size = float(num_bytes)
    for unit in units:
        if size < 1024.0 or unit == units[-1]:
            return f"{size:.2f} {unit}"
        size /= 1024.0
    return f"{size:.2f} B"


def list_files(dir_path: Path, pattern: str = "*") -> list[Path]:
    """
    List files in a directory matching a glob pattern.

    Args:
        dir_path: Directory path.
        pattern: Glob pattern, e.g. "*.png"
    Returns:
        Sorted list of paths.
    """
    if not dir_path.exists():
        return []
    return sorted([p for p in dir_path.glob(pattern) if p.is_file()])


def require(condition: bool, message: str) -> None:
    """
    Assert-like guard with a clean error message.

    Raises:
        RuntimeError if condition is False.
    """
    if not condition:
        raise RuntimeError(message)


def print_section(title: str) -> None:
    """Print a visual section header to the console."""
    line = "=" * max(10, len(title))
    log(line, level="INFO")
    log(title, level="INFO")
    log(line, level="INFO")
