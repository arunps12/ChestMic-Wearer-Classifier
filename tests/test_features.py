"""Tests for feature extraction."""

import numpy as np
import pytest
import tempfile
from pathlib import Path

import soundfile as sf


def test_extract_features_single():
    from wearer_nonwearer.features.extract import extract_features_single

    sr = 16000
    rng = np.random.default_rng(42)
    y = rng.standard_normal(sr * 3).astype(np.float32)

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        sf.write(f.name, y, sr)
        feat = extract_features_single(f.name, sr=sr)

    assert feat.shape == (160,)
    assert feat.dtype == np.float32
    Path(f.name).unlink()
