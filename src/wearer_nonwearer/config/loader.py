"""YAML configuration loader with CLI override support."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load a YAML config file and return as dict."""
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")
    with open(config_path, "r") as fh:
        cfg = yaml.safe_load(fh)
    return cfg


def resolve_scratch_paths(cfg: dict[str, Any]) -> dict[str, Any]:
    """Ensure scratch_root is absolute and expand env-var overrides."""
    scratch = os.environ.get("SCRATCH_ROOT", cfg.get("scratch_root", ""))
    if not scratch:
        raise ValueError("scratch_root must be set in config or SCRATCH_ROOT env var")
    cfg["scratch_root"] = str(Path(scratch).resolve())
    return cfg


def scratch_path(cfg: dict[str, Any], *parts: str) -> Path:
    """Build an absolute path under scratch_root joining parts."""
    root = Path(cfg["scratch_root"])
    for p in parts:
        root = root / p
    return root


def scratch_versioned(cfg: dict[str, Any], *parts: str) -> Path:
    """Build path: scratch_root / <first_part> / version / rest."""
    root = Path(cfg["scratch_root"])
    version = cfg.get("version", "v1")
    if len(parts) == 0:
        return root
    first, *rest = parts
    result = root / first / version
    for r in rest:
        result = result / r
    return result


def get_device(cfg: dict[str, Any], cli_override: str | None = None) -> str:
    """Resolve device: auto | cpu | cuda. Falls back to cpu if CUDA unavailable."""
    choice = cli_override or cfg.get("device", "auto")
    if choice == "auto":
        try:
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"
    return choice
