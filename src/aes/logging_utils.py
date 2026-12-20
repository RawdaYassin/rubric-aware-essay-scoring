"""Centralized logging configuration for data-processing scripts.

Log messages must never include raw essay text, rater text or per-record
privacy flags. Callers should log counts, hashes, paths and aggregate status.
"""

from __future__ import annotations

import logging
import sys

DEFAULT_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"


def configure_logging(level: int | str = logging.INFO, name: str = "aes") -> logging.Logger:
    """Configure a single stderr handler on the package logger."""
    logger = logging.getLogger(name)
    if isinstance(level, str):
        level = getattr(logging, level.upper(), logging.INFO)
    logger.setLevel(level)
    logger.propagate = False
    if not logger.handlers:
        handler = logging.StreamHandler(stream=sys.stderr)
        handler.setFormatter(logging.Formatter(DEFAULT_FORMAT))
        logger.addHandler(handler)
    else:
        for handler in logger.handlers:
            handler.setLevel(level)
    return logger


def get_logger(name: str = "aes") -> logging.Logger:
    """Return a namespaced logger underneath the package logger."""
    if name == "aes":
        return logging.getLogger(name)
    if not name.startswith("aes."):
        name = f"aes.{name}"
    return logging.getLogger(name)
