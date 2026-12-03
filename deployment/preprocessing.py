"""Apply Model 1's saved cleaning, encoding, and scaling rules to one row."""
from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
import pandas as pd


class InputValidationError(ValueError):
    """Raised when an input row cannot be safely transformed."""


def _source_name(model_name: str, rename_map: dict[str, str]) -> str:
    # Reverse the training rename map to find the original feature key used in limits.
    return next((old for old, new in rename_map.items() if new == model_name), model_name)


def transform_row(values: dict[str, Any], artifacts: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    features = artifacts["features"]
    encoders = artifacts["encoders"]
    categorical = encoders["categorical"]["categorical"]
    medians = encoders["medians"]
    limits = artifacts["limits"]
    rename_map = artifacts["rename_map"]
    if set(values) != set(features):
        missing, extra = sorted(set(features) - set(values)), sorted(set(values) - set(features))
        raise InputValidationError(f"Input feature mismatch. Missing: {missing[:8]}; unexpected: {extra[:8]}.")

    encoded: dict[str, float] = {}
    imputed: list[str] = []
    clipped: list[str] = []
    for feature in features:
        if feature.endswith("__encoded"):
            source = feature[:-9]
            if source not in categorical:
                raise InputValidationError(f"No fitted categorical encoder is available for {source}.")
            raw = values[feature]
            if raw is None or (isinstance(raw, float) and math.isnan(raw)):
                raise InputValidationError(f"Select a value for categorical feature {source}.")
            norm = str(raw).strip().upper()
            item = categorical[source]
            if item["encoding"] == "binary":
                val = float(item["mapping"].get(norm, item.get("unknown", 0.0)))
            elif item["encoding"] == "frequency":
                val = float(item["mapping"].get(norm, item.get("unknown", 0.0)))
            elif item["encoding"] == "target_oof":
                val = float(item["mapping"].get(norm, item["prior"]))
            else:
                raise InputValidationError(f"Unsupported fitted encoding type for {source}: {item['encoding']}.")
            encoded[feature] = val
            continue

        raw = values[feature]
        if raw is None or (isinstance(raw, float) and math.isnan(raw)):
            if feature not in medians:
                raise InputValidationError(f"No fitted training median is available for missing {feature}.")
            value = float(medians[feature])
            imputed.append(feature)
        else:
            try:
                value = float(raw)
            except (TypeError, ValueError) as exc:
                raise InputValidationError(f"{feature} must be numeric.") from exc
            if not math.isfinite(value):
                raise InputValidationError(f"{feature} must be a finite number.")

        old_name = _source_name(feature, rename_map)
        # Training standardized temperature to Fahrenheit when a Celsius-like input was observed.
        if feature == "chart_temperature_fahrenheit_mean" and 25 <= value <= 45:
            value = value * 9.0 / 5.0 + 32.0
        limits_key = feature if feature in limits else (old_name if old_name in limits else feature)
        if limits_key in limits:
            lo, hi, source = limits[limits_key]
            lo, hi = float(lo), float(hi)
            if value >= 999999 or (feature not in ("lab_50802_mean", "lab_base_excess_mean") and value < 0):
                value = float(medians[feature])
                if feature not in imputed:
                    imputed.append(feature)
            elif source == "metadata" and not lo <= value <= hi:
                value = float(medians[feature])
                if feature not in imputed:
                    imputed.append(feature)
            elif source == "percentile":
                bounded = min(max(value, lo), hi)
                if bounded != value:
                    clipped.append(feature)
                value = bounded
        elif value >= 999999 or (feature not in ("lab_50802_mean", "lab_base_excess_mean") and value < 0):
            value = float(medians[feature])
            if feature not in imputed:
                imputed.append(feature)
        encoded[feature] = value

    ordered = pd.DataFrame([[encoded[f] for f in features]], columns=features, dtype=np.float32)
    if ordered.shape[1] != len(features) or list(ordered.columns) != features:
        raise InputValidationError("Transformed feature count/order does not match the trained model.")
    try:
        scaled = artifacts["scaler"].transform(ordered)
    except Exception as exc:
        raise InputValidationError(f"Saved scaler could not transform the input: {exc}") from exc
    if not np.isfinite(scaled).all():
        raise InputValidationError("Preprocessing produced a non-finite model input.")
    return pd.DataFrame(scaled, columns=features, dtype=np.float32), {
        "imputed_features": imputed, "clipped_features": clipped,
    }
