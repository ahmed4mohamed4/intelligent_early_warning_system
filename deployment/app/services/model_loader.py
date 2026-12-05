from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import joblib
import xgboost as xgb

from app.config import MODEL_DIR

logger = logging.getLogger(__name__)


@dataclass
class ModelBundle:
    booster: xgb.Booster
    best_iteration: int
    encoders: dict
    scaler: object
    feature_names: list[str]
    pipeline_report: dict
    chart_metadata_path: Path


def load_bundle() -> ModelBundle:
    required = ["xgboost_best.json", "encoders.joblib", "scaler.joblib", "feature_names.json", "pipeline_report.json"]
    missing = [name for name in required if not (MODEL_DIR / name).is_file()]
    if missing:
        raise RuntimeError("Required Model 1 artifacts are unavailable: " + ", ".join(missing))
    try:
        booster = xgb.Booster()
        booster.load_model(str(MODEL_DIR / "xgboost_best.json"))
        best_iteration = booster.attr("best_iteration")
        if best_iteration is None:
            raise RuntimeError("The saved XGBoost best_iteration attribute is missing")
        encoders = joblib.load(MODEL_DIR / "encoders.joblib")
        scaler = joblib.load(MODEL_DIR / "scaler.joblib")
        feature_names = json.loads((MODEL_DIR / "feature_names.json").read_text())
        report = json.loads((MODEL_DIR / "pipeline_report.json").read_text())
    except Exception as exc:
        logger.error("Model artifact loading failed (%s)", type(exc).__name__)
        raise RuntimeError("Model 1 artifacts could not be loaded") from exc
    if len(feature_names) != booster.num_features() or len(feature_names) != scaler.n_features_in_:
        raise RuntimeError("Model feature count does not match the saved preprocessing artifacts")
    if list(encoders.get("feature_names", [])) != feature_names:
        raise RuntimeError("Saved encoder and model feature order do not match")
    return ModelBundle(booster, int(best_iteration), encoders, scaler, feature_names, report,
                       MODEL_DIR / "chart_range_metadata.parquet")
