from __future__ import annotations

import math

import numpy as np
import pandas as pd

from app.services.model_loader import ModelBundle


class InputError(ValueError):
    """Input does not match the saved Model 1 feature contract."""


def raw_schema(bundle: ModelBundle) -> list[str]:
    categorical = list(bundle.encoders["categorical"]["categorical"])
    encoded = {f"{name}__encoded" for name in categorical}
    return [name for name in bundle.feature_names if name not in encoded] + categorical


def prepare_frame(frame: pd.DataFrame, bundle: ModelBundle) -> pd.DataFrame:
    expected = raw_schema(bundle)
    duplicate = frame.columns[frame.columns.duplicated()].tolist()
    if duplicate:
        raise InputError("Duplicate input columns are not allowed.")
    missing = sorted(set(expected) - set(frame.columns))
    extra = sorted(set(frame.columns) - set(expected))
    if missing:
        raise InputError("Missing required columns: " + ", ".join(missing[:20]) + (" …" if len(missing) > 20 else ""))
    if extra:
        raise InputError("Unexpected columns: " + ", ".join(extra[:20]) + (" …" if len(extra) > 20 else ""))

    normalized = {}
    categorical = bundle.encoders["categorical"]["categorical"]
    medians = bundle.encoders["medians"]
    limits = bundle.encoders["limits"]
    for name in expected:
        if name in categorical:
            # Training maps null categories through the explicit UNKNOWN token.
            normalized[name] = frame[name].map(lambda value: "__UNKNOWN__" if pd.isna(value) else str(value))
            continue
        values = pd.to_numeric(frame[name], errors="coerce")
        invalid_text = frame[name].notna() & values.isna()
        if invalid_text.any():
            raise InputError(f"Column '{name}' must contain numeric values or blanks.")
        values = values.astype(float)
        values[~np.isfinite(values)] = np.nan
        # Match model_1.py's temperature normalization and impossible-value rules.
        if name == "chart_temperature_fahrenheit_mean":
            mask = values.between(25, 45)
            values.loc[mask] = values.loc[mask] * 9.0 / 5.0 + 32.0
        allow_negative = name in {"lab_50802_mean", "lab_base_excess_mean"}
        invalid = values >= 999999
        if not allow_negative:
            invalid |= values < 0
        if name in limits and limits[name][2] == "metadata":
            lo, hi, _ = limits[name]
            invalid |= (values < float(lo)) | (values > float(hi))
        values.loc[invalid] = np.nan
        if name in limits and limits[name][2] == "percentile":
            lo, hi, _ = limits[name]
            values = values.clip(lower=float(lo), upper=float(hi))
        normalized[name] = values.fillna(float(medians[name]))
    out = pd.DataFrame(normalized, index=frame.index)

    encoded = {}
    for name in bundle.feature_names:
        if name.endswith("__encoded"):
            original = name[:-9]
            spec = categorical[original]
            mapping = spec["mapping"]
            vals = out[original].map(lambda x: str(x).strip().upper() if x != "__UNKNOWN__" else "__UNKNOWN__")
            encoded[name] = vals.map(mapping).fillna(float(spec.get("unknown", spec.get("prior", 0.0))))
        else:
            encoded[name] = out[name]
    encoded_frame = pd.DataFrame(encoded, columns=bundle.feature_names, index=frame.index)
    if list(encoded_frame.columns) != bundle.feature_names:
        raise InputError("Could not align inputs to the saved model feature order.")
    scaled = bundle.scaler.transform(encoded_frame[bundle.feature_names])
    result = pd.DataFrame(np.asarray(scaled, dtype=np.float32), columns=bundle.feature_names, index=frame.index)
    if not np.isfinite(result.to_numpy()).all():
        raise InputError("Input preprocessing produced a non-finite value.")
    return result
