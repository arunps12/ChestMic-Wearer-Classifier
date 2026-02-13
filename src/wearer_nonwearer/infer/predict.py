"""Phase 6 — Inference: diarization segments → per-speaker p(wearer) → wearer selection."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import xgboost as xgb

from wearer_nonwearer.features.extract import extract_features_single
from wearer_nonwearer.utils.logging import get_logger

log = get_logger(__name__)


def _load_diarization(path: str | Path) -> list[dict]:
    """Load diarization segments from JSONL or CSV.

    Expected fields: audio_path, speaker, start, end
    """
    path = Path(path)
    segments: list[dict] = []

    if path.suffix == ".jsonl":
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    segments.append(json.loads(line))
    elif path.suffix == ".csv":
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                row["start"] = float(row["start"])
                row["end"] = float(row["end"])
                segments.append(row)
    else:
        raise ValueError(f"Unsupported diarization format: {path.suffix}")

    log.info(f"Loaded {len(segments)} diarization segments from {path}")
    return segments


def infer_wearer(
    cfg: dict[str, Any],
    diarization_path: str | Path,
) -> dict:
    """Run wearer inference on diarization output.

    For each segment:
      1. Load the segment audio
      2. Extract features
      3. Predict p(wearer)

    Aggregate per speaker and select the wearer.

    Returns summary dict.
    """
    scratch = Path(cfg["scratch_root"])
    version = cfg.get("version", "v1")
    model_path = scratch / "models" / f"xgb_wearer_{version}.json"

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    model = xgb.XGBClassifier()
    model.load_model(str(model_path))

    feat_cfg = cfg["features"]
    audio_cfg = cfg["audio"]
    sr = audio_cfg["sr"]
    threshold = cfg["inference"]["threshold"]
    min_dur = cfg["inference"]["min_speech_duration_sec"]

    segments = _load_diarization(diarization_path)

    # Per-segment predictions
    speaker_probs: dict[str, list[float]] = {}
    speaker_durations: dict[str, float] = {}
    speaker_segments: dict[str, list[dict]] = {}

    for seg in segments:
        speaker = seg["speaker"]
        audio_path = seg["audio_path"]
        start = float(seg.get("start", 0))
        end = float(seg.get("end", 0))
        seg_dur = end - start

        try:
            # Load segment (full file for now; could use offset/duration)
            import librosa
            y, _ = librosa.load(audio_path, sr=sr, mono=True, offset=start, duration=seg_dur)

            if len(y) < sr * 0.5:  # skip very short segments
                continue

            feat = extract_features_single(
                audio_path,  # For segments from a single file, we'd ideally extract from the array
                sr=sr,
                n_mels=feat_cfg["n_mels"],
                n_fft=feat_cfg["n_fft"],
                hop_length=feat_cfg["hop_length"],
                win_length=feat_cfg["win_length"],
                fmin=feat_cfg["fmin"],
                fmax=feat_cfg["fmax"],
            )

            # Predict
            prob = float(model.predict_proba(feat.reshape(1, -1))[:, 1][0])

            speaker_probs.setdefault(speaker, []).append(prob)
            speaker_durations[speaker] = speaker_durations.get(speaker, 0.0) + seg_dur
            speaker_segments.setdefault(speaker, []).append({
                "audio_path": audio_path,
                "start": start,
                "end": end,
                "p_wearer": prob,
            })

        except Exception as e:
            log.warning(f"Error processing segment: {e}")
            continue

    # Aggregate per speaker
    speaker_summary = {}
    for spk in speaker_probs:
        mean_p = float(np.mean(speaker_probs[spk]))
        total_sec = speaker_durations.get(spk, 0.0)
        speaker_summary[spk] = {
            "mean_p_wearer": mean_p,
            "total_speech_sec": total_sec,
            "n_segments": len(speaker_probs[spk]),
        }

    # Select wearer: highest mean_p with min duration constraint
    candidates = {
        spk: info
        for spk, info in speaker_summary.items()
        if info["total_speech_sec"] >= min_dur
    }

    wearer_speaker = None
    if candidates:
        wearer_speaker = max(candidates, key=lambda s: candidates[s]["mean_p_wearer"])
    else:
        # Fallback: pick best even without meeting duration threshold
        if speaker_summary:
            wearer_speaker = max(speaker_summary, key=lambda s: speaker_summary[s]["mean_p_wearer"])
            log.warning("No speaker met min duration constraint; selecting best available")

    result = {
        "wearer_speaker": wearer_speaker,
        "speaker_summary": speaker_summary,
        "wearer_segments": speaker_segments.get(wearer_speaker, []) if wearer_speaker else [],
        "non_wearer_segments": {
            spk: segs
            for spk, segs in speaker_segments.items()
            if spk != wearer_speaker
        },
        "threshold": threshold,
        "min_speech_duration_sec": min_dur,
    }

    log.info(f"Wearer speaker: {wearer_speaker}")
    if wearer_speaker and wearer_speaker in speaker_summary:
        info = speaker_summary[wearer_speaker]
        log.info(f"  mean_p={info['mean_p_wearer']:.4f}, "
                 f"total_sec={info['total_speech_sec']:.1f}, "
                 f"n_segments={info['n_segments']}")

    # Save result
    report_dir = scratch / "reports" / "eval"
    report_dir.mkdir(parents=True, exist_ok=True)
    out_path = report_dir / f"inference_result_{version}.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2, default=str)
    log.info(f"Inference result saved: {out_path}")

    return result
