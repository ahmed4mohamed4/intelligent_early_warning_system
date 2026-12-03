"""Load the existing trained model and fitted preprocessing artifacts."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import xgboost as xgb

from config import (
    ENCODERS_PATH,
    FEATURE_NAMES_PATH,
    MODEL_PATH,
    OUTLIER_LIMITS_PATH,
    PIPELINE_REPORT_PATH,
    RENAME_MAP_PATH,
    SCALER_PATH,
)


class ArtifactError(RuntimeError):
    """Raised when model artifacts are absent or internally inconsistent."""


def load_artifacts() -> dict[str, Any]:
    paths = [MODEL_PATH, FEATURE_NAMES_PATH, ENCODERS_PATH, SCALER_PATH,
             PIPELINE_REPORT_PATH, OUTLIER_LIMITS_PATH, RENAME_MAP_PATH]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise ArtifactError("Missing Model 1 artifact(s): " + ", ".join(missing))
    try:
        features = json.loads(FEATURE_NAMES_PATH.read_text(encoding="utf-8"))
        encoders = joblib.load(ENCODERS_PATH)
        scaler = joblib.load(SCALER_PATH)
        report = json.loads(PIPELINE_REPORT_PATH.read_text(encoding="utf-8"))
        fallback_limits = json.loads(OUTLIER_LIMITS_PATH.read_text(encoding="utf-8"))["limits"]
        rename_map = json.loads(RENAME_MAP_PATH.read_text(encoding="utf-8"))
        booster = xgb.Booster()
        booster.load_model(str(MODEL_PATH))
    except Exception as exc:
        raise ArtifactError(f"Could not load Model 1 artifacts: {exc}") from exc

    if not isinstance(features, list) or not features or len(features) != len(set(features)):
        raise ArtifactError("feature_names.json must contain a non-empty unique feature list.")
    if len(features) != scaler.n_features_in_:
        raise ArtifactError(
            f"Feature metadata has {len(features)} columns but the scaler expects {scaler.n_features_in_}."
        )
    scaler_names = list(getattr(scaler, "feature_names_in_", []))
    if scaler_names and scaler_names != features:
        raise ArtifactError("Scaler feature names/order do not match feature_names.json.")
    if booster.num_features() != len(features):
        raise ArtifactError(
            f"Model expects {booster.num_features()} features; metadata lists {len(features)}."
        )
    expected = encoders.get("feature_names")
    if expected != features:
        raise ArtifactError("Encoder feature names/order do not match feature_names.json.")
    # The encoder bundle contains the percentile limits refit on the training split;
    # the standalone outlier file is the pre-fit source metadata.
    limits = encoders.get("limits") or fallback_limits
    return {"booster": booster, "features": features, "encoders": encoders,
            "scaler": scaler, "report": report, "limits": limits,
            "rename_map": rename_map}
