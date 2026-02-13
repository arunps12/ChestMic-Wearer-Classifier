"""Phase 5 (cont.) — Evaluate trained XGBoost model."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import xgboost as xgb
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    average_precision_score,
)

from wearer_nonwearer.utils.logging import get_logger

log = get_logger(__name__)


def evaluate_model(cfg: dict[str, Any], split: str = "test") -> dict:
    """Load model + test features, compute metrics, save report.

    Returns dict of metrics.
    """
    scratch = Path(cfg["scratch_root"])
    version = cfg.get("version", "v1")
    feat_dir = scratch / "features" / f"xgb_features_{version}"
    model_path = scratch / "models" / f"xgb_wearer_{version}.json"

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    X = np.load(feat_dir / f"X_{split}.npy")
    y = np.load(feat_dir / f"y_{split}.npy")

    log.info(f"Evaluating on {split}: X={X.shape}")

    model = xgb.XGBClassifier()
    model.load_model(str(model_path))

    y_prob = model.predict_proba(X)[:, 1]
    threshold = cfg["inference"].get("threshold", 0.5)
    y_pred = (y_prob >= threshold).astype(int)

    # Metrics
    roc_auc = float(roc_auc_score(y, y_prob))
    pr_auc = float(average_precision_score(y, y_prob))
    f1 = float(f1_score(y, y_pred))
    acc = float(accuracy_score(y, y_pred))
    cm = confusion_matrix(y, y_pred).tolist()
    report = classification_report(y, y_pred, target_names=["non_wearer", "wearer"], output_dict=True)

    metrics = {
        "split": split,
        "threshold": threshold,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "f1": f1,
        "accuracy": acc,
        "confusion_matrix": cm,
        "classification_report": report,
        "n_samples": len(y),
        "label_dist": {"non_wearer": int((y == 0).sum()), "wearer": int((y == 1).sum())},
    }

    log.info(f"ROC-AUC: {roc_auc:.4f}")
    log.info(f"PR-AUC:  {pr_auc:.4f}")
    log.info(f"F1:      {f1:.4f}")
    log.info(f"Acc:     {acc:.4f}")
    log.info(f"Confusion matrix:\n{np.array(cm)}")

    # Save report
    report_dir = scratch / "reports" / "eval"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f"eval_{split}_{version}.json"
    with open(report_path, "w") as f:
        json.dump(metrics, f, indent=2)
    log.info(f"Report saved: {report_path}")

    return metrics
