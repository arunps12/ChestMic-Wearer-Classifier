"""Phase 2 — Master manifest builder.

Produces ``master_manifest_v1.jsonl`` as the single source of truth.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from wearer_nonwearer.utils.logging import get_logger

log = get_logger(__name__)


def build_master_manifest(
    cfg: dict[str, Any],
    rows: list[dict] | None = None,
) -> Path:
    """Build (or rebuild from existing exports) the master manifest.

    If *rows* is provided, write them directly.
    Otherwise, scan the export directories and build from filenames.
    """
    scratch = Path(cfg["scratch_root"])
    version = cfg.get("version", "v1")
    export_root = scratch / "data_hf" / "export" / version
    manifest_path = export_root / f"master_manifest_{version}.jsonl"

    if rows is None:
        log.info("Scanning export directories to rebuild manifest...")
        rows = []
        for label_dir in sorted(export_root.iterdir()):
            if not label_dir.is_dir():
                continue
            label = label_dir.name  # adult_male, adult_female, child, background
            source = "vaani" if label.startswith("adult") else "audioset"
            for wav in sorted(label_dir.glob("*.wav")):
                rows.append({
                    "audio_path": str(wav),
                    "label": label,
                    "source": source,
                    "speaker_id": "",
                    "meta": {},
                })

    # Write manifest
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Summary
    counts = Counter(r["label"] for r in rows)
    log.info(f"Master manifest written: {manifest_path}")
    for label, cnt in sorted(counts.items()):
        log.info(f"  {label}: {cnt}")
    log.info(f"  total: {len(rows)}")

    # Write summary report
    report_dir = scratch / "data_hf" / "reports" / version
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / "master_manifest_summary.json"
    with open(report_path, "w") as f:
        json.dump({"counts": dict(counts), "total": len(rows), "path": str(manifest_path)}, f, indent=2)

    return manifest_path


def load_master_manifest(cfg: dict[str, Any]) -> list[dict]:
    """Load the master manifest JSONL and return as list of dicts."""
    scratch = Path(cfg["scratch_root"])
    version = cfg.get("version", "v1")
    manifest_path = scratch / "data_hf" / "export" / version / f"master_manifest_{version}.jsonl"

    if not manifest_path.exists():
        raise FileNotFoundError(f"Master manifest not found: {manifest_path}")

    rows = []
    with open(manifest_path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    log.info(f"Loaded {len(rows)} rows from {manifest_path}")
    return rows
