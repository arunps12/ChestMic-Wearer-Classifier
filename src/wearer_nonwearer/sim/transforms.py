"""Audio transforms for wearer / non_wearer simulation.

All transforms operate on float32 numpy arrays at a fixed sample rate.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfilt


def rms_normalize(y: np.ndarray, target_dbfs: float = -20.0) -> np.ndarray:
    """RMS-normalize waveform to target dBFS."""
    rms = np.sqrt(np.mean(y ** 2) + 1e-12)
    target_rms = 10 ** (target_dbfs / 20.0)
    return y * (target_rms / rms)


def low_pass_filter(y: np.ndarray, cutoff: float, sr: int = 16000, order: int = 5) -> np.ndarray:
    """Apply Butterworth low-pass filter."""
    nyq = sr / 2.0
    if cutoff >= nyq:
        return y
    norm_cutoff = cutoff / nyq
    sos = butter(order, norm_cutoff, btype="low", output="sos")
    return sosfilt(sos, y).astype(np.float32)


def add_noise(speech: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """Mix speech and noise at a given SNR (dB).

    Noise is looped or trimmed to match speech length.
    """
    # Match lengths
    if len(noise) < len(speech):
        repeats = int(np.ceil(len(speech) / len(noise)))
        noise = np.tile(noise, repeats)
    noise = noise[: len(speech)]

    speech_power = np.mean(speech ** 2) + 1e-12
    noise_power = np.mean(noise ** 2) + 1e-12
    target_noise_power = speech_power / (10 ** (snr_db / 10.0))
    scale = np.sqrt(target_noise_power / noise_power)
    return (speech + scale * noise).astype(np.float32)


def simple_reverb(y: np.ndarray, sr: int = 16000, wet: float = 0.05) -> np.ndarray:
    """Very simple comb-filter reverb (placeholder for real RIR convolution).

    For v1, we just add a delayed copy at *wet* gain.
    """
    delay_samples = int(0.02 * sr)  # ~20 ms
    reverb = np.zeros_like(y)
    reverb[delay_samples:] = y[:-delay_samples] * wet
    return (y + reverb).astype(np.float32)


def apply_wearer_transform(
    speech: np.ndarray,
    noise: np.ndarray,
    sr: int,
    rng: np.random.Generator,
    *,
    rms_target_dbfs: float = -20.0,
    snr_range: tuple[float, float] = (20, 35),
    lpf_cutoff_range: tuple[float, float] = (8000, 12000),
    lpf_probability: float = 0.5,
    reverb_probability: float = 0.2,
    reverb_wet_range: tuple[float, float] = (0.01, 0.05),
) -> np.ndarray:
    """Apply wearer (on-body) channel simulation to a speech clip."""
    y = rms_normalize(speech, rms_target_dbfs)

    # Optional mild LPF
    if rng.random() < lpf_probability:
        cutoff = rng.uniform(*lpf_cutoff_range)
        y = low_pass_filter(y, cutoff, sr)

    # Add noise at high SNR
    snr = rng.uniform(*snr_range)
    y = add_noise(y, noise, snr)

    # Optional tiny reverb
    if rng.random() < reverb_probability:
        wet = rng.uniform(*reverb_wet_range)
        y = simple_reverb(y, sr, wet)

    # Re-normalize after processing
    y = rms_normalize(y, rms_target_dbfs)
    return y


def apply_non_wearer_transform(
    speech: np.ndarray,
    noise: np.ndarray,
    sr: int,
    rng: np.random.Generator,
    *,
    rms_target_dbfs: float = -20.0,
    snr_range: tuple[float, float] = (0, 20),
    lpf_cutoff_range: tuple[float, float] = (3000, 8000),
    lpf_probability: float = 0.9,
    reverb_probability: float = 0.4,
    reverb_wet_range: tuple[float, float] = (0.05, 0.15),
) -> np.ndarray:
    """Apply non_wearer (off-body) channel simulation to a speech clip."""
    y = rms_normalize(speech, rms_target_dbfs)

    # Stronger LPF (simulate HF loss from distance / off-axis)
    if rng.random() < lpf_probability:
        cutoff = rng.uniform(*lpf_cutoff_range)
        y = low_pass_filter(y, cutoff, sr)

    # Add noise at lower SNR
    snr = rng.uniform(*snr_range)
    y = add_noise(y, noise, snr)

    # Optional reverb / coloration
    if rng.random() < reverb_probability:
        wet = rng.uniform(*reverb_wet_range)
        y = simple_reverb(y, sr, wet)

    # Re-normalize
    y = rms_normalize(y, rms_target_dbfs)
    return y
