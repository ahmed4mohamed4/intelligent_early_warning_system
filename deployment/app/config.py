from pathlib import Path

DEPLOYMENT_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = DEPLOYMENT_DIR.parent
MODEL_DIR = PROJECT_ROOT / "models" / "saved_models" / "model_1"
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_CSV_ROWS = 10_000
MAX_CSV_COLUMNS = 500
HORIZON_HOURS = 6
DISCLAIMER = (
    "This application is a research and clinical decision-support prototype. "
    "Its predictions are not a medical diagnosis and must not replace professional clinical judgment."
)
