"""Phase 1 — Download / export datasets to scratch.

Handles:
- ARTPARK-IISc/Vaani  (adults, streaming mode)
- confit/audioset-16khz-wds  (child speech + background, webdataset shards)
"""

from __future__ import annotations

import hashlib
import io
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


def _cleanup_shard(local_tar: str | Path | None, tmp_dir: Path) -> None:
    """Delete a downloaded tar shard and its HF cache artefacts.

    Called after each shard is processed to avoid filling the disk — the
    564 child shards alone consume ~640 GB.
    """
    if local_tar is not None:
        try:
            Path(local_tar).unlink(missing_ok=True)
        except OSError:
            pass
    # Also prune the HF download cache (.cache/huggingface/download/) that
    # accumulates .lock / .incomplete files.
    hf_dl_cache = tmp_dir / ".cache" / "huggingface" / "download"
    if hf_dl_cache.is_dir():
        import shutil
        shutil.rmtree(hf_dl_cache, ignore_errors=True)


def _set_hf_env(cfg: dict[str, Any]) -> None:
    """Redirect HuggingFace caches to scratch and load .env if present."""
    # Load .env file (for HF_TOKEN etc.) — won't override existing env vars
    from dotenv import load_dotenv
    load_dotenv()

    hf_cache = str(Path(cfg["scratch_root"]) / "hf_cache")
    os.environ.setdefault("HF_HOME", hf_cache)
    os.environ.setdefault("HF_DATASETS_CACHE", f"{hf_cache}/datasets")
    os.environ.setdefault("TRANSFORMERS_CACHE", f"{hf_cache}/transformers")
    os.environ.setdefault("HF_HUB_CACHE", f"{hf_cache}/hub")
    log.info(f"HF_HOME set to {os.environ['HF_HOME']}")


def _get_hf_token() -> str | None:
    """Return HF_TOKEN from environment, or None."""
    return os.environ.get("HF_TOKEN")


# ── Vaani export ─────────────────────────────────────────────────────

def _export_vaani(cfg: dict[str, Any]) -> list[dict]:
    """Stream Vaani dataset, filter by gender, export mono 16 kHz WAVs."""
    import io

    from datasets import Audio, load_dataset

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
            token=_get_hf_token(),
        )
        # Disable library audio decoding (avoids torchcodec dependency);
        # we decode the raw bytes ourselves with soundfile.
        ds = ds.cast_column("audio", Audio(decode=False))

        count = len(existing)
        skipped = 0             # track rows to skip (already exported)
        gender_seen = 0         # total matching-gender rows seen so far

        if count > 0:
            log.info(f"Resuming {label}: {count} already exported, fast-skipping...")

        for row in tqdm(ds, desc=f"Vaani {label}", total=target_count,
                        initial=count):
            if count >= target_count:
                break

            # Filter by gender
            row_gender = str(row.get("gender", "")).strip().lower()
            if row_gender != gender:
                continue

            gender_seen += 1

            # Fast-skip: if we already have this file, don't decode audio
            if gender_seen <= count:
                skipped += 1
                continue

            # Extract audio from raw bytes using soundfile
            audio_data = row.get("audio", {})
            if not isinstance(audio_data, dict):
                continue

            raw_bytes = audio_data.get("bytes")
            audio_path = audio_data.get("path")

            if raw_bytes:
                # Decode in-memory bytes
                array, orig_sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
            elif audio_path:
                # Fallback: read from file path
                array, orig_sr = sf.read(audio_path, dtype="float32")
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
        child_files = api.list_repo_files(repo_id, repo_type="dataset", token=_get_hf_token())
        child_tars = sorted([f for f in child_files if f.startswith(child_prefix) and f.endswith(".tar")])
    except Exception as e:
        log.warning(f"Could not list repo files: {e}")
        child_tars = []

    for tar_name in tqdm(child_tars, desc="Child shards"):
        if child_count >= child_target:
            break
        local_tar = None
        try:
            local_tar = hf_hub_download(
                repo_id, tar_name, repo_type="dataset",
                local_dir=str(tmp_dir),
                local_dir_use_symlinks=False,
                token=_get_hf_token(),
            )
            dataset = wds.WebDataset(str(local_tar))
            shard_logged = False
            for sample in dataset:
                if child_count >= child_target:
                    break

                if not shard_logged:
                    log.debug(f"Child shard {tar_name} keys: "
                              f"{[k for k in sample if not k.startswith('__')]}")
                    shard_logged = True

                # Parse JSON metadata from raw bytes
                raw_json = sample.get("json")
                if raw_json is None:
                    continue
                meta = json.loads(raw_json) if isinstance(raw_json, (bytes, str)) else raw_json

                labels_raw = meta.get("label", [])
                if isinstance(labels_raw, str):
                    labels_raw = [labels_raw]

                # Check if any child label matches
                if not any(cl in lab for cl in child_labels for lab in labels_raw):
                    continue

                # Find audio bytes — check common audio extensions
                audio_bytes = None
                for akey in ("wav", "flac", "mp3", "ogg"):
                    if akey in sample and isinstance(sample[akey], bytes):
                        audio_bytes = sample[akey]
                        break

                if audio_bytes is None:
                    continue

                try:
                    y, orig_sr = sf.read(io.BytesIO(audio_bytes))

                    if orig_sr != sr:
                        import librosa
                        y = librosa.resample(y, orig_sr=orig_sr, target_sr=sr)

                    if y.ndim > 1:
                        y = y.mean(axis=1)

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
                except Exception as e:
                    log.debug(f"Skipping child sample: {e}")
                    continue

        except Exception as e:
            log.error(f"Error processing child shard {tar_name}: "
                      f"{type(e).__name__}: {e}", exc_info=True)
            continue
        finally:
            # Delete the downloaded tar to avoid filling the disk
            _cleanup_shard(local_tar, tmp_dir)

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
        local_tar = None
        try:
            local_tar = hf_hub_download(
                repo_id, tar_name, repo_type="dataset",
                local_dir=str(tmp_dir),
                local_dir_use_symlinks=False,
                token=_get_hf_token(),
            )
            dataset = wds.WebDataset(str(local_tar))
            shard_logged = False
            for sample in dataset:
                if bg_count >= bg_target:
                    break

                if not shard_logged:
                    log.debug(f"BG shard {tar_name} keys: "
                              f"{[k for k in sample if not k.startswith('__')]}")
                    shard_logged = True

                # Parse JSON metadata from raw bytes
                raw_json = sample.get("json")
                if raw_json is None:
                    continue
                meta = json.loads(raw_json) if isinstance(raw_json, (bytes, str)) else raw_json

                labels_raw = meta.get("label", [])
                if isinstance(labels_raw, str):
                    labels_raw = [labels_raw]

                # Exclude speech/vocal labels
                if any(ex in lab for ex in bg_exclude for lab in labels_raw):
                    continue

                # Find audio bytes — check common audio extensions
                audio_bytes = None
                for akey in ("wav", "flac", "mp3", "ogg"):
                    if akey in sample and isinstance(sample[akey], bytes):
                        audio_bytes = sample[akey]
                        break

                if audio_bytes is None:
                    continue

                try:
                    y, orig_sr = sf.read(io.BytesIO(audio_bytes))

                    if orig_sr != sr:
                        import librosa
                        y = librosa.resample(y, orig_sr=orig_sr, target_sr=sr)

                    if y.ndim > 1:
                        y = y.mean(axis=1)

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
                except Exception as e:
                    log.debug(f"Skipping background sample: {e}")
                    continue

        except Exception as e:
            log.error(f"Error processing bg shard {tar_name}: "
                      f"{type(e).__name__}: {e}", exc_info=True)
            continue
        finally:
            _cleanup_shard(local_tar, tmp_dir)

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
