"""
Shared logging, sanitization, timing, and formatting utilities.
"""

import json
import logging
import os
import re
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from utils.config import get_log_level


def get_logger(name: str) -> logging.Logger:
    """Create or retrieve a module logger with a consistent formatter."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(getattr(logging, get_log_level(), logging.INFO))
    return logger


def sanitize_filename(filename: str, default_name: str = "uploaded_reviews.csv") -> str:
    """Strip directory traversal components and unsafe characters from a filename."""
    if not filename:
        return default_name
    base = os.path.basename(str(filename)).strip()
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", base)
    if not safe or safe in {".", ".."}:
        return default_name
    return safe


def ensure_dir(path: str | Path) -> Path:
    """Create a directory (including parents) if it does not already exist."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def load_json_safe(path: str | Path, default: Any = None) -> Any:
    """Read JSON safely, returning `default` if the file does not exist or fails to parse."""
    p = Path(path)
    if not p.exists():
        return default
    try:
        with p.open("r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return default


def save_json_safe(path: str | Path, payload: Any) -> Path:
    """Write JSON safely with UTF-8 encoding and parent directory creation."""
    p = Path(path)
    ensure_dir(p.parent)
    with p.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False, default=str)
    return p


def truncate_text(text: str, max_chars: int = 240) -> str:
    """Truncate text cleanly at word boundaries for table and evidence display."""
    clean = re.sub(r"\s+", " ", str(text or "")).strip()
    if len(clean) <= max_chars:
        return clean
    cutoff = clean[: max_chars - 3].rsplit(" ", 1)[0]
    if not cutoff:
        cutoff = clean[: max_chars - 3]
    return f"{cutoff}..."


@contextmanager
def timer():
    """Context manager measuring elapsed wall-clock seconds."""
    start = time.perf_counter()
    result = {"elapsed_sec": 0.0}
    try:
        yield result
    finally:
        result["elapsed_sec"] = round(time.perf_counter() - start, 4)

