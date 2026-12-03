"""Deployment paths and prediction settings for Model 1."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = PROJECT_ROOT / "models" / "saved_models" / "model_1"
MODEL_PATH = ARTIFACT_DIR / "xgboost_best.json"
FEATURE_NAMES_PATH = ARTIFACT_DIR / "feature_names.json"
ENCODERS_PATH = ARTIFACT_DIR / "encoders.joblib"
SCALER_PATH = ARTIFACT_DIR / "scaler.joblib"
PIPELINE_REPORT_PATH = ARTIFACT_DIR / "pipeline_report.json"
OUTLIER_LIMITS_PATH = ARTIFACT_DIR / "outlier_limits.json"
RENAME_MAP_PATH = ARTIFACT_DIR / "rename_map.json"
CHART_METADATA_PATH = ARTIFACT_DIR / "chart_range_metadata.parquet"

PREDICTION_THRESHOLD = 0.5
HORIZON_HOURS = 6
