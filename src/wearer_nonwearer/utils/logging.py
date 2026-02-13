"""Logging utilities — rich-based console + file logging."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from rich.console import Console
from rich.logging import RichHandler

_console = Console(stderr=True)


def setup_logging(
    level: str = "INFO",
    log_file: Path | None = None,
) -> logging.Logger:
    """Configure root logger with rich console handler and optional file handler."""
    root = logging.getLogger("wnw")
    root.setLevel(getattr(logging, level.upper(), logging.INFO))

    # Remove existing handlers
    root.handlers.clear()

    # Rich console handler
    rich_handler = RichHandler(
        console=_console,
        show_time=True,
        show_path=False,
        markup=True,
    )
    rich_handler.setLevel(logging.DEBUG)
    root.addHandler(rich_handler)

    # Optional file handler
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, mode="a")
        fh.setLevel(logging.DEBUG)
        fmt = logging.Formatter("%(asctime)s | %(name)s | %(levelname)s | %(message)s")
        fh.setFormatter(fmt)
        root.addHandler(fh)

    return root


def get_logger(name: str = "wnw") -> logging.Logger:
    """Return a named child logger under the wnw namespace."""
    return logging.getLogger(f"wnw.{name}")
