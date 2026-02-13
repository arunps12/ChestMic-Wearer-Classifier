"""Phase 4 — Feature extraction: log-mel 80 bins + CMVN + mean/std pooling → 160D."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import librosa
import numpy as np
from tqdm import tqdm

from wearer_nonwearer.utils.audio import load_audio
from wearer_nonwearer.utils.logging import get_logger

log = get_logger(__name__)


def extract_features_single(
    audio_path: str | Path,
    sr: int = 16000,
    n_mels: int = 80,
    n_fft: int = 2048,
    hop_length: int = 512,
    win_length: int = 2048,
    fmin: float = 0,
    fmax: float = 8000,
) -> np.ndarray:
    """Extract 160-D feature vector from a single audio file.

    Pipeline:
      1. Load audio (mono, target sr)
      2. Compute log-mel spectrogram (80 bins)
      3. Per-utterance CMVN (zero mean, unit variance per mel bin)
      4. Pool: concat(mean_over_time, std_over_time) → 160D
    """
    y, _ = load_audio(audio_path, sr=sr, mono=True)

    # Log-mel spectrogram  (n_mels × T)
    mel = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        n_mels=n_mels,
        fmin=fmin,
        fmax=fmax,
    )
    log_mel = librosa.power_to_db(mel, ref=np.max)  # (n_mels, T)

    # Per-utterance CMVN
    mean = log_mel.mean(axis=1, keepdims=True)
    std = log_mel.std(axis=1, keepdims=True) + 1e-8
    log_mel_cmvn = (log_mel - mean) / std  # (n_mels, T)

    # Pooling: mean + std over time → 160D
    feat_mean = log_mel_cmvn.mean(axis=1)  # (80,)
    feat_std = log_mel_cmvn.std(axis=1)    # (80,)
    features = np.concatenate([feat_mean, feat_std])  # (160,)

    return features.astype(np.float32)


def extract_features_from_manifest(
    cfg: dict[str, Any],
    split_name: str | None = None,
) -> dict[str, Path]:
    """Extract features for all rows in a split manifest and save to scratch.

    If *split_name* is None, extract for all splits (train, val, test).

    Returns dict mapping split_name → saved .npy path for X.
    """
    scratch = Path(cfg["scratch_root"])
    version = cfg.get("version", "v1")
    feat_cfg = cfg["features"]
    audio_cfg = cfg["audio"]
    sr = audio_cfg["sr"]

    feat_dir = scratch / "features" / f"xgb_features_{version}"
    feat_dir.mkdir(parents=True, exist_ok=True)

    split_dir = scratch / "manifests" / "splits"
    splits = [split_name] if split_name else ["train", "val", "test"]

    result_paths: dict[str, Path] = {}

    for split in splits:
        manifest_path = split_dir / f"{split}.jsonl"
        if not manifest_path.exists():
            log.warning(f"Split manifest not found: {manifest_path}")
            continue

        rows = []
        with open(manifest_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))

        log.info(f"Extracting features for {split}: {len(rows)} rows")

        X_list = []
        y_list = []
        skipped = 0

        for row in tqdm(rows, desc=f"Features [{split}]"):
            try:
                feat = extract_features_single(
                    row["audio_path"],
                    sr=sr,
                    n_mels=feat_cfg["n_mels"],
                    n_fft=feat_cfg["n_fft"],
                    hop_length=feat_cfg["hop_length"],
                    win_length=feat_cfg["win_length"],
                    fmin=feat_cfg["fmin"],
                    fmax=feat_cfg["fmax"],
                )
                X_list.append(feat)
                label_int = 1 if row["label"] == "wearer" else 0
                y_list.append(label_int)
            except Exception as e:
                skipped += 1
                continue

        if skipped:
            log.warning(f"Skipped {skipped} files in {split}")

        X = np.array(X_list, dtype=np.float32)
        y = np.array(y_list, dtype=np.int32)

        x_path = feat_dir / f"X_{split}.npy"
        y_path = feat_dir / f"y_{split}.npy"
        np.save(x_path, X)
        np.save(y_path, y)
        log.info(f"  Saved {x_path} shape={X.shape}")
        log.info(f"  Saved {y_path} shape={y.shape}")

        result_paths[split] = x_path

    return result_paths
