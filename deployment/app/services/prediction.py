from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb

from app.config import HORIZON_HOURS
from app.services.model_loader import ModelBundle
from app.services.preprocessing import prepare_frame


def predict_frame(frame: pd.DataFrame, bundle: ModelBundle) -> tuple[np.ndarray, np.ndarray]:
    prepared = prepare_frame(frame, bundle)
    probabilities = np.asarray(bundle.booster.predict(
        xgb.DMatrix(prepared, feature_names=bundle.feature_names),
        iteration_range=(0, bundle.best_iteration + 1),
    ))
    # The original notebook evaluates the saved best iteration at threshold 0.5.
    classes = (probabilities >= 0.5).astype(int)
    return classes, probabilities


def result_dict(predicted_class: int, probability: float) -> dict:
    return {
        "predicted_class": int(predicted_class),
        "predicted_label": "Deterioration within 6 hours" if predicted_class == 1 else "No deterioration within 6 hours",
        "deterioration_probability": float(probability),
        "prediction_horizon_hours": HORIZON_HOURS,
        "decision_rule": "Training evaluation threshold (probability >= 0.5).",
    }
