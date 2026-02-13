"""Phase 3 — Simulate wearer vs non_wearer datasets (Option B: pre-generate).

The SAME speech pool is used for both classes to ensure speaker-invariance.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

from wearer_nonwearer.data.manifest import load_master_manifest
from wearer_nonwearer.sim.transforms import (
    apply_non_wearer_transform,
    apply_wearer_transform,
)
from wearer_nonwearer.utils.audio import load_audio, save_audio, trim_or_pad
from wearer_nonwearer.utils.logging import get_logger

log = get_logger(__name__)


def _load_pools(
    master_rows: list[dict],
    min_dur: float,
    sr: int,
) -> tuple[list[dict], list[dict]]:
    """Split master manifest into speech pool and noise pool."""
    speech_labels = {"adult_male", "adult_female", "child"}
    noise_labels = {"background"}

    speech_pool = [r for r in master_rows if r["label"] in speech_labels]
    noise_pool = [r for r in master_rows if r["label"] in noise_labels]

    log.info(f"Speech pool: {len(speech_pool)}  |  Noise pool: {len(noise_pool)}")
    return speech_pool, noise_pool


def simulate_dataset(cfg: dict[str, Any]) -> Path:
    """Generate synthetic wearer + non_wearer WAVs and write manifests.

    Returns path to the wearer manifest.
    """
    master_rows = load_master_manifest(cfg)
    sim_cfg = cfg["simulation"]
    audio_cfg = cfg["audio"]
    scratch = Path(cfg["scratch_root"])
    version = cfg.get("version", "v1")
    sr = audio_cfg["sr"]
    clip_len = int(audio_cfg["clip_duration_sec"] * sr)
    min_dur = audio_cfg.get("min_duration_sec", 1.0)
    samples_per_class = sim_cfg["samples_per_class"]
    seed = sim_cfg["seed"]
    rms_target = sim_cfg["rms_target_dbfs"]

    rng = np.random.default_rng(seed)

    speech_pool, noise_pool = _load_pools(master_rows, min_dur, sr)

    if len(speech_pool) == 0:
        raise RuntimeError("Speech pool is empty — run download-export first")
    if len(noise_pool) == 0:
        raise RuntimeError("Noise pool is empty — run download-export first")

    # Output dirs
    wearer_dir = scratch / "exports" / "synthetic_audio" / version / "wearer"
    nonwearer_dir = scratch / "exports" / "synthetic_audio" / version / "non_wearer"
    wearer_dir.mkdir(parents=True, exist_ok=True)
    nonwearer_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = scratch / "manifests" / f"wearer_manifest_{version}.jsonl"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    # Check if already generated
    existing_w = len(list(wearer_dir.glob("*.wav")))
    existing_nw = len(list(nonwearer_dir.glob("*.wav")))
    if existing_w >= samples_per_class and existing_nw >= samples_per_class:
        log.info("[yellow]Skipping[/yellow] simulation: targets already met")
        if manifest_path.exists():
            return manifest_path

    wearer_params = sim_cfg["wearer"]
    nonwearer_params = sim_cfg["non_wearer"]

    # Preload noise clips
    log.info("Preloading noise clips...")
    noise_arrays: list[np.ndarray] = []
    for nr in tqdm(noise_pool[:500], desc="Loading noise"):
        try:
            y, _ = load_audio(nr["audio_path"], sr=sr, mono=True)
            if len(y) > sr * min_dur:
                noise_arrays.append(y)
        except Exception:
            continue

    if len(noise_arrays) == 0:
        raise RuntimeError("No valid noise clips loaded")
    log.info(f"Loaded {len(noise_arrays)} noise clips")

    # Shuffle speech pool deterministically; duplicate to create paired samples
    speech_indices = rng.permutation(len(speech_pool))
    # We need samples_per_class items; cycle if needed
    if len(speech_indices) < samples_per_class:
        repeats = int(np.ceil(samples_per_class / len(speech_indices)))
        speech_indices = np.tile(speech_indices, repeats)
    speech_indices = speech_indices[:samples_per_class]

    rows: list[dict] = []

    for i, sp_idx in enumerate(tqdm(speech_indices, desc="Simulating")):
        speech_row = speech_pool[sp_idx]

        try:
            speech, _ = load_audio(speech_row["audio_path"], sr=sr, mono=True)
        except Exception:
            continue

        if len(speech) < sr * min_dur:
            continue

        speech = trim_or_pad(speech, clip_len)
        noise = noise_arrays[rng.integers(0, len(noise_arrays))]

        # ── wearer version ──
        y_w = apply_wearer_transform(
            speech, noise, sr, rng,
            rms_target_dbfs=rms_target,
            snr_range=tuple(wearer_params["snr_range"]),
            lpf_cutoff_range=tuple(wearer_params["lpf_cutoff_range"]),
            lpf_probability=wearer_params["lpf_probability"],
            reverb_probability=wearer_params["reverb_probability"],
            reverb_wet_range=tuple(wearer_params["reverb_wet_range"]),
        )
        w_path = wearer_dir / f"wearer_{i:06d}.wav"
        save_audio(w_path, y_w, sr)

        rows.append({
            "audio_path": str(w_path),
            "label": "wearer",
            "source_label": speech_row["label"],
            "source_audio": speech_row["audio_path"],
            "speaker_id": speech_row.get("speaker_id", ""),
            "meta": {},
        })

        # ── non_wearer version ──
        y_nw = apply_non_wearer_transform(
            speech, noise, sr, rng,
            rms_target_dbfs=rms_target,
            snr_range=tuple(nonwearer_params["snr_range"]),
            lpf_cutoff_range=tuple(nonwearer_params["lpf_cutoff_range"]),
            lpf_probability=nonwearer_params["lpf_probability"],
            reverb_probability=nonwearer_params["reverb_probability"],
            reverb_wet_range=tuple(nonwearer_params["reverb_wet_range"]),
        )
        nw_path = nonwearer_dir / f"non_wearer_{i:06d}.wav"
        save_audio(nw_path, y_nw, sr)

        rows.append({
            "audio_path": str(nw_path),
            "label": "non_wearer",
            "source_label": speech_row["label"],
            "source_audio": speech_row["audio_path"],
            "speaker_id": speech_row.get("speaker_id", ""),
            "meta": {},
        })

    # Write manifest
    with open(manifest_path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    counts = Counter(r["label"] for r in rows)
    log.info(f"Simulation manifest: {manifest_path}")
    for label, cnt in sorted(counts.items()):
        log.info(f"  {label}: {cnt}")

    return manifest_path


# ── Train/val/test splitting ─────────────────────────────────────────

def build_splits(cfg: dict[str, Any]) -> dict[str, Path]:
    """Split wearer_manifest into train/val/test by speaker_id where available."""
    scratch = Path(cfg["scratch_root"])
    version = cfg.get("version", "v1")
    manifest_path = scratch / "manifests" / f"wearer_manifest_{version}.jsonl"

    if not manifest_path.exists():
        raise FileNotFoundError(f"Wearer manifest not found: {manifest_path}")

    rows = []
    with open(manifest_path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    split_cfg = cfg["training"]["split_ratios"]
    seed = cfg["training"]["seed"]
    rng = np.random.default_rng(seed)

    # Group by speaker_id (if available) for speaker-disjoint splitting
    speakers: dict[str, list[dict]] = {}
    no_speaker: list[dict] = []
    for r in rows:
        sid = r.get("speaker_id", "")
        if sid:
            speakers.setdefault(sid, []).append(r)
        else:
            no_speaker.append(r)

    train_rows, val_rows, test_rows = [], [], []

    # Speaker-disjoint split for rows with speaker_id
    if speakers:
        speaker_ids = list(speakers.keys())
        rng.shuffle(speaker_ids)
        n = len(speaker_ids)
        n_train = int(n * split_cfg["train"])
        n_val = int(n * split_cfg["val"])

        train_sids = set(speaker_ids[:n_train])
        val_sids = set(speaker_ids[n_train : n_train + n_val])
        test_sids = set(speaker_ids[n_train + n_val :])

        for sid, grp in speakers.items():
            if sid in train_sids:
                train_rows.extend(grp)
            elif sid in val_sids:
                val_rows.extend(grp)
            else:
                test_rows.extend(grp)

    # Stratified random split for rows without speaker_id
    if no_speaker:
        rng.shuffle(no_speaker)
        n = len(no_speaker)
        n_train = int(n * split_cfg["train"])
        n_val = int(n * split_cfg["val"])
        train_rows.extend(no_speaker[:n_train])
        val_rows.extend(no_speaker[n_train : n_train + n_val])
        test_rows.extend(no_speaker[n_train + n_val :])

    # Write split files
    split_dir = scratch / "manifests" / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, split_rows in [("train", train_rows), ("val", val_rows), ("test", test_rows)]:
        p = split_dir / f"{name}.jsonl"
        with open(p, "w") as f:
            for r in split_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        paths[name] = p
        counts = Counter(r["label"] for r in split_rows)
        log.info(f"  {name}: {len(split_rows)} rows — {dict(counts)}")

    return paths
