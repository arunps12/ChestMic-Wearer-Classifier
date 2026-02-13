"""Phase 1 — Download / export datasets to scratch.

Handles:
- ARTPARK-IISc/Vaani  (adults, streaming mode)
- confit/audioset-16khz-wds  (child speech + background, webdataset shards)
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from tqdm import tqdm

from wearer_nonwearer.utils.audio import load_audio, save_audio
from wearer_nonwearer.utils.logging import get_logger

log = get_logger(__name__)


# ── helpers ──────────────────────────────────────────────────────────

def _deterministic_filename(source: str, idx: int, extra: str = "") -> str:
    """Generate a deterministic filename from source + index."""
    tag = f"{source}_{idx}_{extra}"
    h = hashlib.md5(tag.encode()).hexdigest()[:12]
    return f"{source}_{idx:06d}_{h}.wav"


def _set_hf_env(cfg: dict[str, Any]) -> None:
    """Redirect HuggingFace caches to scratch."""
    hf_cache = str(Path(cfg["scratch_root"]) / "hf_cache")
    os.environ.setdefault("HF_HOME", hf_cache)
    os.environ.setdefault("HF_DATASETS_CACHE", f"{hf_cache}/datasets")
    os.environ.setdefault("TRANSFORMERS_CACHE", f"{hf_cache}/transformers")
    os.environ.setdefault("HF_HUB_CACHE", f"{hf_cache}/hub")
    log.info(f"HF_HOME set to {os.environ['HF_HOME']}")


# ── Vaani export ─────────────────────────────────────────────────────

def _export_vaani(cfg: dict[str, Any]) -> list[dict]:
    """Stream Vaani dataset, filter by gender, export mono 16 kHz WAVs."""
    from datasets import load_dataset

    vaani_cfg = cfg["datasets"]["vaani"]
    scratch = Path(cfg["scratch_root"])
    version = cfg.get("version", "v1")
    sr = vaani_cfg["sr"]

    manifests: list[dict] = []

    for gender, target_count in [
        ("male", vaani_cfg["adult_male_count"]),
        ("female", vaani_cfg["adult_female_count"]),
    ]:
        label = f"adult_{gender}"
        out_dir = scratch / "data_hf" / "export" / version / label
        out_dir.mkdir(parents=True, exist_ok=True)

        existing = list(out_dir.glob("*.wav"))
        if len(existing) >= target_count:
            log.info(f"[yellow]Skipping[/yellow] {label}: already have {len(existing)} files")
            # Rebuild manifest entries from existing files
            for p in sorted(existing)[:target_count]:
                manifests.append({
                    "audio_path": str(p),
                    "label": label,
                    "source": "vaani",
                    "speaker_id": "",
                    "meta": {},
                })
            continue

        log.info(f"Downloading Vaani → {label} (target={target_count})")

        ds = load_dataset(
            vaani_cfg["repo_id"],
            vaani_cfg.get("config"),
            split=vaani_cfg.get("split", "train"),
            streaming=True,
            trust_remote_code=True,
        )

        count = len(existing)
        start_idx = count

        for row in tqdm(ds, desc=f"Vaani {label}", total=target_count):
            if count >= target_count:
                break

            # Filter by gender
            row_gender = str(row.get("gender", "")).strip().lower()
            if row_gender != gender:
                continue

            # Extract audio array
            audio_data = row.get("audio", {})
            if isinstance(audio_data, dict):
                array = np.array(audio_data.get("array", []), dtype=np.float32)
                orig_sr = audio_data.get("sampling_rate", sr)
            else:
                continue

            if len(array) == 0:
                continue

            # Resample if needed
            if orig_sr != sr:
                import librosa
                array = librosa.resample(array, orig_sr=orig_sr, target_sr=sr)

            # Mono (already should be, but ensure)
            if array.ndim > 1:
                array = array.mean(axis=-1)

            speaker_id = str(row.get("speaker_id", row.get("speakerid", "")))
            fname = _deterministic_filename("vaani", count, label)
            out_path = out_dir / fname
            save_audio(out_path, array, sr)

            manifests.append({
                "audio_path": str(out_path),
                "label": label,
                "source": "vaani",
                "speaker_id": speaker_id,
                "meta": {
                    "district": vaani_cfg.get("config", ""),
                    "gender": gender,
                },
            })
            count += 1

        log.info(f"Exported {count} files for {label}")

    return manifests


# ── AudioSet WebDataset export ───────────────────────────────────────

def _export_audioset(cfg: dict[str, Any]) -> list[dict]:
    """Download minimal AudioSet shards and export child + background clips."""
    from huggingface_hub import HfApi, hf_hub_download

    audioset_cfg = cfg["datasets"]["audioset"]
    scratch = Path(cfg["scratch_root"])
    version = cfg.get("version", "v1")
    sr = audioset_cfg["sr"]

    child_labels = set(audioset_cfg["child_labels"])
    bg_exclude = set(audioset_cfg["background_exclude_labels"])

    child_dir = scratch / "data_hf" / "export" / version / "child"
    bg_dir = scratch / "data_hf" / "export" / version / "background"
    tmp_dir = scratch / "data_hf" / "raw" / version / "audioset_wds_tmp"
    child_dir.mkdir(parents=True, exist_ok=True)
    bg_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    child_target = audioset_cfg["child_target_count"]
    bg_target = audioset_cfg["background_target_count"]

    manifests: list[dict] = []

    # Check existing counts
    existing_child = len(list(child_dir.glob("*.wav")))
    existing_bg = len(list(bg_dir.glob("*.wav")))

    if existing_child >= child_target and existing_bg >= bg_target:
        log.info("[yellow]Skipping[/yellow] AudioSet: targets already met")
        for p in sorted(child_dir.glob("*.wav"))[:child_target]:
            manifests.append({
                "audio_path": str(p),
                "label": "child",
                "source": "audioset",
                "speaker_id": "",
                "meta": {},
            })
        for p in sorted(bg_dir.glob("*.wav"))[:bg_target]:
            manifests.append({
                "audio_path": str(p),
                "label": "background",
                "source": "audioset",
                "speaker_id": "",
                "meta": {},
            })
        return manifests

    import webdataset as wds

    api = HfApi()
    repo_id = audioset_cfg["repo_id"]

    child_count = existing_child
    bg_count = existing_bg

    # Process child shards (2m/train)
    log.info("Processing AudioSet child shards...")
    child_prefix = audioset_cfg["child_shards_prefix"]
    try:
        child_files = api.list_repo_files(repo_id, repo_type="dataset")
        child_tars = sorted([f for f in child_files if f.startswith(child_prefix) and f.endswith(".tar")])
    except Exception as e:
        log.warning(f"Could not list repo files: {e}")
        child_tars = []

    for tar_name in tqdm(child_tars, desc="Child shards"):
        if child_count >= child_target:
            break
        try:
            local_tar = hf_hub_download(
                repo_id, tar_name, repo_type="dataset",
                cache_dir=str(tmp_dir),
            )
            dataset = wds.WebDataset(local_tar).decode("pil")
            for sample in dataset:
                if child_count >= child_target:
                    break
                # Check labels in json metadata
                meta = {}
                for key in ["json", "cls"]:
                    if key in sample:
                        if isinstance(sample[key], dict):
                            meta = sample[key]
                        break

                labels_raw = meta.get("labels", meta.get("tags", []))
                if isinstance(labels_raw, str):
                    labels_raw = [labels_raw]

                # Check if any child label matches
                if not any(cl in lab for cl in child_labels for lab in labels_raw):
                    continue

                # Get audio bytes
                audio_bytes = None
                for akey in ["flac", "wav", "mp3", "ogg"]:
                    if akey in sample:
                        audio_bytes = sample[akey]
                        break

                if audio_bytes is None:
                    continue

                # Write temp and reload at target sr
                import tempfile
                with tempfile.NamedTemporaryFile(suffix=".flac", delete=False) as tmp:
                    if isinstance(audio_bytes, bytes):
                        tmp.write(audio_bytes)
                    else:
                        continue
                    tmp_path = tmp.name

                try:
                    y, _ = load_audio(tmp_path, sr=sr, mono=True)
                    fname = _deterministic_filename("audioset_child", child_count, "child")
                    out_path = child_dir / fname
                    save_audio(out_path, y, sr)
                    manifests.append({
                        "audio_path": str(out_path),
                        "label": "child",
                        "source": "audioset",
                        "speaker_id": "",
                        "meta": {"original_labels": labels_raw},
                    })
                    child_count += 1
                finally:
                    Path(tmp_path).unlink(missing_ok=True)

        except Exception as e:
            log.warning(f"Error processing {tar_name}: {e}")
            continue

    log.info(f"Exported {child_count} child clips")

    # Process background shards (20k/train)
    log.info("Processing AudioSet background shards...")
    bg_prefix = audioset_cfg["background_shards_prefix"]
    try:
        bg_tars = sorted([f for f in child_files if f.startswith(bg_prefix) and f.endswith(".tar")])
    except Exception:
        bg_tars = []

    for tar_name in tqdm(bg_tars, desc="Background shards"):
        if bg_count >= bg_target:
            break
        try:
            local_tar = hf_hub_download(
                repo_id, tar_name, repo_type="dataset",
                cache_dir=str(tmp_dir),
            )
            dataset = wds.WebDataset(local_tar).decode("pil")
            for sample in dataset:
                if bg_count >= bg_target:
                    break
                meta = {}
                for key in ["json", "cls"]:
                    if key in sample:
                        if isinstance(sample[key], dict):
                            meta = sample[key]
                        break

                labels_raw = meta.get("labels", meta.get("tags", []))
                if isinstance(labels_raw, str):
                    labels_raw = [labels_raw]

                # Exclude speech/vocal labels
                if any(ex in lab for ex in bg_exclude for lab in labels_raw):
                    continue

                audio_bytes = None
                for akey in ["flac", "wav", "mp3", "ogg"]:
                    if akey in sample:
                        audio_bytes = sample[akey]
                        break

                if audio_bytes is None:
                    continue

                import tempfile
                with tempfile.NamedTemporaryFile(suffix=".flac", delete=False) as tmp:
                    if isinstance(audio_bytes, bytes):
                        tmp.write(audio_bytes)
                    else:
                        continue
                    tmp_path = tmp.name

                try:
                    y, _ = load_audio(tmp_path, sr=sr, mono=True)
                    fname = _deterministic_filename("audioset_bg", bg_count, "background")
                    out_path = bg_dir / fname
                    save_audio(out_path, y, sr)
                    manifests.append({
                        "audio_path": str(out_path),
                        "label": "background",
                        "source": "audioset",
                        "speaker_id": "",
                        "meta": {"original_labels": labels_raw},
                    })
                    bg_count += 1
                finally:
                    Path(tmp_path).unlink(missing_ok=True)

        except Exception as e:
            log.warning(f"Error processing {tar_name}: {e}")
            continue

    log.info(f"Exported {bg_count} background clips")
    return manifests


# ── Public API ───────────────────────────────────────────────────────

def download_and_export(cfg: dict[str, Any]) -> list[dict]:
    """Run full download+export pipeline. Returns combined manifest rows."""
    _set_hf_env(cfg)
    rows: list[dict] = []
    rows.extend(_export_vaani(cfg))
    rows.extend(_export_audioset(cfg))
    log.info(f"Total export rows: {len(rows)}")
    return rows
