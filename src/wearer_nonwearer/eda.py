"""Phase 7 — EDA & sanity checks.

Can be run as: uv run python -m wearer_nonwearer.eda --config configs/v1.yaml
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import click
import numpy as np

from wearer_nonwearer.config.loader import load_config, resolve_scratch_paths
from wearer_nonwearer.utils.audio import get_duration_sec, load_audio, save_audio
from wearer_nonwearer.utils.logging import get_logger, setup_logging

log = get_logger(__name__)


def eda_manifest_stats(cfg: dict[str, Any]) -> None:
    """Print duration stats and label distribution from master manifest."""
    scratch = Path(cfg["scratch_root"])
    version = cfg.get("version", "v1")
    manifest_path = scratch / "data_hf" / "export" / version / f"master_manifest_{version}.jsonl"

    if not manifest_path.exists():
        log.warning(f"Master manifest not found: {manifest_path}")
        return

    rows = []
    with open(manifest_path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    log.info(f"Master manifest: {len(rows)} rows")
    label_counts = Counter(r["label"] for r in rows)
    for label, cnt in sorted(label_counts.items()):
        log.info(f"  {label}: {cnt}")

    # Duration check (sample)
    log.info("Sampling durations (first 50 per label)...")
    for label in sorted(label_counts.keys()):
        label_rows = [r for r in rows if r["label"] == label][:50]
        durations = []
        for r in label_rows:
            try:
                dur = get_duration_sec(r["audio_path"])
                durations.append(dur)
            except Exception:
                continue
        if durations:
            arr = np.array(durations)
            log.info(f"  {label}: mean={arr.mean():.2f}s, std={arr.std():.2f}s, "
                     f"min={arr.min():.2f}s, max={arr.max():.2f}s")


def eda_sr_check(cfg: dict[str, Any], n_samples: int = 20) -> None:
    """Spot-check sample rates of exported files."""
    import soundfile as sf

    scratch = Path(cfg["scratch_root"])
    version = cfg.get("version", "v1")
    export_root = scratch / "data_hf" / "export" / version

    log.info(f"Spot-checking sample rates ({n_samples} files)...")
    all_wavs = list(export_root.rglob("*.wav"))
    rng = np.random.default_rng(42)
    if len(all_wavs) > n_samples:
        indices = rng.choice(len(all_wavs), n_samples, replace=False)
        sample = [all_wavs[i] for i in indices]
    else:
        sample = all_wavs

    for p in sample:
        info = sf.info(str(p))
        status = "OK" if info.samplerate == 16000 else f"MISMATCH({info.samplerate})"
        log.info(f"  {p.name}: sr={info.samplerate} ch={info.channels} [{status}]")


def eda_paired_samples(cfg: dict[str, Any], n_pairs: int = 5) -> None:
    """Generate paired wearer/non_wearer from same speech clip for listening.

    Logs paths so user can listen and verify difference is channel, not speaker.
    """
    from wearer_nonwearer.data.manifest import load_master_manifest
    from wearer_nonwearer.sim.transforms import apply_wearer_transform, apply_non_wearer_transform
    from wearer_nonwearer.utils.audio import trim_or_pad

    scratch = Path(cfg["scratch_root"])
    version = cfg.get("version", "v1")
    sr = cfg["audio"]["sr"]
    clip_len = int(cfg["audio"]["clip_duration_sec"] * sr)
    sim_cfg = cfg["simulation"]
    rms_target = sim_cfg["rms_target_dbfs"]

    try:
        master_rows = load_master_manifest(cfg)
    except FileNotFoundError:
        log.warning("Master manifest not found — skipping paired samples.")
        return

    speech_rows = [r for r in master_rows if r["label"] in {"adult_male", "adult_female", "child"}]
    noise_rows = [r for r in master_rows if r["label"] == "background"]

    if not speech_rows or not noise_rows:
        log.warning("Not enough data for paired samples.")
        return

    rng = np.random.default_rng(42)
    indices = rng.choice(len(speech_rows), min(n_pairs, len(speech_rows)), replace=False)

    noise_arr, _ = load_audio(noise_rows[0]["audio_path"], sr=sr, mono=True)
    eda_dir = scratch / "reports" / "eda"
    eda_dir.mkdir(parents=True, exist_ok=True)

    log.info(f"Generating {n_pairs} paired samples for listening...")
    for i, idx in enumerate(indices):
        row = speech_rows[idx]
        try:
            speech, _ = load_audio(row["audio_path"], sr=sr, mono=True)
        except Exception:
            continue
        speech = trim_or_pad(speech, clip_len)

        w_params = sim_cfg["wearer"]
        nw_params = sim_cfg["non_wearer"]

        y_w = apply_wearer_transform(
            speech, noise_arr, sr, rng,
            rms_target_dbfs=rms_target,
            snr_range=tuple(w_params["snr_range"]),
            lpf_cutoff_range=tuple(w_params["lpf_cutoff_range"]),
            lpf_probability=1.0,  # force for demo
            reverb_probability=0.0,
        )
        y_nw = apply_non_wearer_transform(
            speech, noise_arr, sr, rng,
            rms_target_dbfs=rms_target,
            snr_range=tuple(nw_params["snr_range"]),
            lpf_cutoff_range=tuple(nw_params["lpf_cutoff_range"]),
            lpf_probability=1.0,
            reverb_probability=0.0,
        )

        w_path = eda_dir / f"pair_{i:02d}_wearer.wav"
        nw_path = eda_dir / f"pair_{i:02d}_non_wearer.wav"
        save_audio(w_path, y_w, sr)
        save_audio(nw_path, y_nw, sr)

        log.info(f"  Pair {i}: source={row['label']}")
        log.info(f"    wearer:     {w_path}")
        log.info(f"    non_wearer: {nw_path}")

    log.info("Listen to pairs — difference should be clarity/noise/HF, not voice identity.")


@click.command("eda")
@click.option("--config", required=True, type=click.Path(exists=True))
def eda_cli(config: str) -> None:
    """Phase 7 — EDA and sanity checks."""
    setup_logging("INFO")
    cfg = load_config(config)
    cfg = resolve_scratch_paths(cfg)

    eda_manifest_stats(cfg)
    eda_sr_check(cfg)
    eda_paired_samples(cfg)
    log.info("EDA complete.")


if __name__ == "__main__":
    eda_cli()
