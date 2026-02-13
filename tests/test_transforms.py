"""Tests for audio transforms (simulation)."""

import numpy as np
import pytest

from wearer_nonwearer.sim.transforms import (
    add_noise,
    apply_non_wearer_transform,
    apply_wearer_transform,
    low_pass_filter,
    rms_normalize,
    simple_reverb,
)


@pytest.fixture
def speech():
    rng = np.random.default_rng(42)
    return rng.standard_normal(16000 * 4).astype(np.float32)


@pytest.fixture
def noise():
    rng = np.random.default_rng(99)
    return rng.standard_normal(16000 * 4).astype(np.float32)


def test_rms_normalize(speech):
    y = rms_normalize(speech, -20.0)
    rms = np.sqrt(np.mean(y ** 2))
    expected = 10 ** (-20.0 / 20.0)
    assert abs(rms - expected) < 1e-4


def test_low_pass_filter(speech):
    y = low_pass_filter(speech, cutoff=4000, sr=16000)
    assert y.shape == speech.shape


def test_add_noise(speech, noise):
    mixed = add_noise(speech, noise, snr_db=20.0)
    assert mixed.shape == speech.shape


def test_wearer_transform(speech, noise):
    rng = np.random.default_rng(42)
    y = apply_wearer_transform(speech, noise, sr=16000, rng=rng)
    assert y.shape == speech.shape


def test_non_wearer_transform(speech, noise):
    rng = np.random.default_rng(42)
    y = apply_non_wearer_transform(speech, noise, sr=16000, rng=rng)
    assert y.shape == speech.shape


def test_speaker_invariance(speech, noise):
    """Same speech → wearer and non_wearer should differ in spectral content, not identity."""
    rng_w = np.random.default_rng(42)
    rng_nw = np.random.default_rng(42)
    y_w = apply_wearer_transform(speech, noise, sr=16000, rng=rng_w)
    y_nw = apply_non_wearer_transform(speech, noise, sr=16000, rng=rng_nw)
    # They should be different
    assert not np.allclose(y_w, y_nw, atol=1e-3)
