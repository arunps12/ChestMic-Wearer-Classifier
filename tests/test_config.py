"""Tests for config loader."""

from pathlib import Path

import pytest
import yaml


@pytest.fixture
def tmp_config(tmp_path: Path) -> Path:
    """Write a minimal config YAML for testing."""
    cfg = {
        "scratch_root": str(tmp_path / "scratch"),
        "version": "v1",
        "device": "cpu",
        "audio": {"sr": 16000, "mono": True, "clip_duration_sec": 4.0, "min_duration_sec": 1.0},
        "features": {
            "n_mels": 80,
            "n_fft": 2048,
            "hop_length": 512,
            "win_length": 2048,
            "fmin": 0,
            "fmax": 8000,
        },
        "simulation": {
            "seed": 42,
            "rms_target_dbfs": -20.0,
            "samples_per_class": 10,
            "wearer": {
                "snr_range": [20, 35],
                "lpf_cutoff_range": [8000, 12000],
                "lpf_probability": 0.5,
                "reverb_probability": 0.2,
                "reverb_wet_range": [0.01, 0.05],
            },
            "non_wearer": {
                "snr_range": [0, 20],
                "lpf_cutoff_range": [3000, 8000],
                "lpf_probability": 0.9,
                "reverb_probability": 0.4,
                "reverb_wet_range": [0.05, 0.15],
            },
        },
        "training": {
            "split_ratios": {"train": 0.8, "val": 0.1, "test": 0.1},
            "seed": 42,
            "xgb_params": {
                "objective": "binary:logistic",
                "eval_metric": "logloss",
                "max_depth": 6,
                "learning_rate": 0.1,
                "n_estimators": 10,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "random_state": 42,
                "tree_method": "hist",
            },
        },
        "inference": {"min_speech_duration_sec": 30.0, "threshold": 0.5},
    }
    p = tmp_path / "test_config.yaml"
    with open(p, "w") as f:
        yaml.dump(cfg, f)
    return p


def test_load_config(tmp_config: Path):
    from wearer_nonwearer.config.loader import load_config, resolve_scratch_paths

    cfg = load_config(tmp_config)
    cfg = resolve_scratch_paths(cfg)
    assert "scratch_root" in cfg
    assert cfg["version"] == "v1"


def test_scratch_setup(tmp_config: Path):
    from wearer_nonwearer.config.loader import load_config, resolve_scratch_paths
    from wearer_nonwearer.utils.scratch import setup_scratch, verify_scratch

    cfg = load_config(tmp_config)
    cfg = resolve_scratch_paths(cfg)
    setup_scratch(cfg)
    assert verify_scratch(cfg)
