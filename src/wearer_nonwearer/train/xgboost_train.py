"""Phase 5 — Train XGBoost binary classifier."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import xgboost as xgb

from wearer_nonwearer.utils.logging import get_logger

log = get_logger(__name__)


def train_xgboost(cfg: dict[str, Any]) -> Path:
    """Train XGBoost on extracted features and save model to scratch.

    Returns path to saved model JSON.
    """
    scratch = Path(cfg["scratch_root"])
    version = cfg.get("version", "v1")
    feat_dir = scratch / "features" / f"xgb_features_{version}"

    # Load features
    X_train = np.load(feat_dir / "X_train.npy")
    y_train = np.load(feat_dir / "y_train.npy")
    X_val = np.load(feat_dir / "X_val.npy")
    y_val = np.load(feat_dir / "y_val.npy")

    log.info(f"Training data: X={X_train.shape}, y={y_train.shape}")
    log.info(f"Validation data: X={X_val.shape}, y={y_val.shape}")
    log.info(f"Train label dist: 0={int((y_train==0).sum())}, 1={int((y_train==1).sum())}")
    log.info(f"Val label dist:   0={int((y_val==0).sum())}, 1={int((y_val==1).sum())}")

    xgb_cfg = cfg["training"]["xgb_params"]

    # Resolve tree_method and device for GPU
    tree_method = xgb_cfg.get("tree_method", "auto")
    device = "cpu"
    if tree_method == "auto":
        import shutil
        tree_method = "hist"
        if shutil.which("nvidia-smi") is not None:
            device = "cuda"

    params = {
        "objective": xgb_cfg["objective"],
        "eval_metric": xgb_cfg["eval_metric"],
        "max_depth": xgb_cfg["max_depth"],
        "learning_rate": xgb_cfg["learning_rate"],
        "n_estimators": xgb_cfg["n_estimators"],
        "subsample": xgb_cfg["subsample"],
        "colsample_bytree": xgb_cfg["colsample_bytree"],
        "random_state": xgb_cfg["random_state"],
        "tree_method": tree_method,
        "device": device,
        "verbosity": 1,
    }

    log.info(f"XGBoost params: {params}")

    model = xgb.XGBClassifier(**params)
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        verbose=True,
    )

    # Save model
    model_dir = scratch / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / f"xgb_wearer_{version}.json"
    model.save_model(str(model_path))
    log.info(f"Model saved: {model_path}")

    return model_path
