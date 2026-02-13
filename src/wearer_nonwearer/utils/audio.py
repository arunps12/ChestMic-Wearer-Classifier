"""Audio I/O and DSP utilities."""

from __future__ import annotations

import numpy as np
import soundfile as sf
from pathlib import Path


def load_audio(path: str | Path, sr: int = 16000, mono: bool = True) -> tuple[np.ndarray, int]:
    """Load audio file, resample to *sr*, optionally convert to mono.

    Returns (waveform_float32, sample_rate).
    """
    import librosa

    y, orig_sr = librosa.load(str(path), sr=sr, mono=mono)
    return y.astype(np.float32), sr


def save_audio(path: str | Path, y: np.ndarray, sr: int = 16000) -> Path:
    """Save waveform as mono 16-bit PCM WAV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), y, sr, subtype="PCM_16")
    return path


def rms_normalize(y: np.ndarray, target_dbfs: float = -20.0) -> np.ndarray:
    """RMS-normalize a waveform to *target_dbfs*."""
    rms = np.sqrt(np.mean(y ** 2) + 1e-12)
    target_rms = 10 ** (target_dbfs / 20.0)
    return y * (target_rms / rms)


def trim_or_pad(y: np.ndarray, target_len: int) -> np.ndarray:
    """Trim or zero-pad waveform to exactly *target_len* samples."""
    if len(y) >= target_len:
        return y[:target_len]
    return np.pad(y, (0, target_len - len(y)), mode="constant")


def get_duration_sec(path: str | Path) -> float:
    """Return duration in seconds without loading entire file."""
    info = sf.info(str(path))
    return info.duration
