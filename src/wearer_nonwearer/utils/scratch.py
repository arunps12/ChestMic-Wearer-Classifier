"""Scratch directory management — verify / create expected layout."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from wearer_nonwearer.utils.logging import get_logger

log = get_logger(__name__)

# Directories that must exist under scratch_root (relative)
REQUIRED_DIRS = [
    "hf_cache",
    "data_hf/raw/{version}",
    "data_hf/raw/{version}/audioset_wds_tmp",
    "data_hf/export/{version}/adult_male",
    "data_hf/export/{version}/adult_female",
    "data_hf/export/{version}/child",
    "data_hf/export/{version}/background",
    "data_hf/export/{version}",             # for master_manifest
    "data_hf/manifest/{version}",
    "data_hf/reports/{version}",
    "exports/synthetic_audio/{version}/wearer",
    "exports/synthetic_audio/{version}/non_wearer",
    "manifests/splits",
    "features/xgb_features_{version}",
    "models",
    "reports/eda",
    "reports/eval",
]


def setup_scratch(cfg: dict[str, Any]) -> None:
    """Create all expected scratch directories if they don't exist."""
    root = Path(cfg["scratch_root"])
    version = cfg.get("version", "v1")
    log.info(f"Setting up scratch directories under: {root}")

    for tpl in REQUIRED_DIRS:
        rel = tpl.format(version=version)
        d = root / rel
        d.mkdir(parents=True, exist_ok=True)
        log.info(f"  [green]✓[/green] {d}")

    log.info("Scratch directory setup complete.")


def verify_scratch(cfg: dict[str, Any]) -> bool:
    """Return True if all expected directories exist."""
    root = Path(cfg["scratch_root"])
    version = cfg.get("version", "v1")
    ok = True
    for tpl in REQUIRED_DIRS:
        rel = tpl.format(version=version)
        d = root / rel
        if not d.is_dir():
            log.warning(f"  Missing: {d}")
            ok = False
    return ok
