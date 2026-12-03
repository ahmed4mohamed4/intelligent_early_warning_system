"""Prediction wrapper with shape and probability validation."""
from __future__ import annotations

import numpy as np
import xgboost as xgb

from config import PREDICTION_THRESHOLD
from preprocessing import InputValidationError


def predict(scaled_row, artifacts):
    features = artifacts["features"]
    if list(scaled_row.columns) != features or scaled_row.shape != (1, len(features)):
        raise InputValidationError("Prediction input columns/count do not match the trained model.")
    try:
        # The training iterator converted feature frames to NumPy, so the saved Booster
        # is positional and has no feature-name metadata. Validate names above, then
        # pass an ordered array as training did.
        matrix = xgb.DMatrix(scaled_row.to_numpy(dtype=np.float32, copy=False))
        best_iteration = artifacts["booster"].attr("best_iteration")
        kwargs = {"iteration_range": (0, int(best_iteration) + 1)} if best_iteration is not None else {}
        probability = float(artifacts["booster"].predict(matrix, **kwargs)[0])
    except Exception as exc:
        raise InputValidationError(f"XGBoost prediction failed: {exc}") from exc
    if not np.isfinite(probability) or not 0 <= probability <= 1:
        raise InputValidationError("The model returned an invalid probability.")
    return {"probability": probability, "prediction": int(probability >= PREDICTION_THRESHOLD),
            "threshold": PREDICTION_THRESHOLD}
