# CareSignal · Model 1 deployment

Local FastAPI and browser application for the repository's existing **Model 1 — Patient Deterioration Prediction**. It predicts the saved binary target for the next six hours. It does not train or alter the model.

> This application is a research and clinical decision-support prototype. Its predictions are not a medical diagnosis and must not replace professional clinical judgment.

## Model and input contract

The app loads the native trained XGBoost model at `../models/saved_models/model_1/xgboost_best.json`, plus `encoders.joblib`, `scaler.joblib`, `feature_names.json`, and `pipeline_report.json`. The JSON is an actual XGBoost booster (binary logistic objective, 421 features, 1,317 trees), not an optimization report. The target is the OR of new hypotension, vasopressor, ventilation, or AKI events represented by `y_hypo_6h`, `y_pressor_6h`, `y_vent_6h`, and `y_aki_6h`, among `valid_6h=1` windows.

Inputs must be one **already aggregated Model 1 hourly feature row**, using the 414 numeric feature columns and 7 categorical columns provided by `/api/schema` and `GET /api/template.csv`. They are not arbitrary hospital event exports. The repository's data aggregation jobs that produce this row are outside this deployment and are not re-run by the web app. A blank numeric field uses the saved training median; a blank categorical field follows the training `__UNKNOWN__` handling. Outlier rules and temperature normalization are applied from the saved preprocessing logic. The fitted category maps and fitted RobustScaler are reused; no inference fitting occurs. The schema contains no verified user-facing units for these merged features, so none are claimed.

The original preparation used within-stay forward fill for selected chart features, with the training median before the first observation. Here, each submitted row is explicitly one observation and no longitudinal patient context is supplied; a missing value for those features therefore takes the same saved median fallback available for a first observation. Batch rows are treated independently, never forward-filled across patients.

Inference uses the saved `best_iteration` attribute and the same iteration range used for test evaluation in `models/model_1.ipynb`. That notebook evaluates at threshold `0.5`, which is used here. Labels are class 0 “No deterioration within 6 hours” and class 1 “Deterioration within 6 hours.” The probability is the model's logistic output; it is not presented as a calibrated clinical risk estimate.

## Run locally

From the repository root:

```bash
cd deployment
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run.py
```

Open `http://127.0.0.1:8000`. Configure the bind address with `HOST` and `PORT`, for example `HOST=0.0.0.0 PORT=8080 python run.py`. The application itself does not need network access to make predictions. Fonts and layout use local system fallbacks; no external assets are required.

The model artifacts must remain in their original repository location at `models/saved_models/model_1/`. Paths are resolved from the app files, not the current shell directory. The artifacts use Python joblib and are trusted repository files; only load them from a trusted source.

## Use the application

### Single patient

Search the dynamically generated feature groups, enter any available values, and leave unobserved features blank. Blank values use training-fitted median or unknown-category handling. The submitted request still includes all feature names so the backend can validate the exact schema. Results show the predicted class and model probability.

### CSV batch

Download the template from the dashboard or `/api/template.csv`, provide one patient observation per row, and upload the CSV. All 421 expected input columns are required; values may be blank only where the saved preprocessing supports missing input. Extra or missing columns and nonnumeric values in numeric features are rejected. Limits are 20 MB and 10,000 rows. Valid results preserve all submitted columns and append `predicted_class`, `predicted_label`, `deterioration_probability`, and `prediction_status`. CSV results are generated in memory and are not retained by the app.

There is no patient-ID column in the model schema. If the user includes an additional identifier column, it is rejected as an unexpected model input; do not put direct identifiers in uploads. The results table displays submitted input columns and prediction fields only.

## API

- `GET /` — dashboard
- `GET /health` — process and model availability
- `GET /api/schema` — feature contract and available category options
- `GET /api/template.csv` — empty schema-aligned template
- `POST /api/predict` — one JSON object with the 421 schema columns
- `POST /api/predict/csv` — multipart upload field named `file`

`/docs` exposes FastAPI's local interactive API documentation. Input errors return HTTP 422; unsupported file types return 415; oversized files or row sets return 413. Batch responses include result rows preserving all original input columns and appending outputs; the browser creates the downloadable CSV locally.

## Architecture

- `app/api/routes.py` handles request validation, CSV processing, and responses.
- `app/services/model_loader.py` loads and validates model assets once at application startup.
- `app/services/preprocessing.py` reuses saved feature order, mappings, limits, medians, and scaler.
- `app/services/prediction.py` applies the native XGBoost booster.
- `app/templates` and `app/static` contain the standalone HTML, CSS, and JavaScript dashboard.

Uploaded files are read in memory, are not logged, and are not saved. The app does not serve the model directory. It rejects a batch as a whole when the schema or values are invalid rather than returning partial predictions.

## Troubleshooting

- **Model unavailable:** check that all required artifacts are present under `models/saved_models/model_1/` and that Python can load the XGBoost/joblib versions. `/health` returns `model_available: false` when startup loading fails; detailed paths and stack traces are intentionally not exposed by the API.
- **Missing columns:** use the generated CSV template. Input names are exact and case-sensitive.
- **Unexpected columns:** remove identifier, target, or unrelated fields. Model targets and IDs are not model inputs.
- **Invalid numeric values:** use a number or leave the cell blank; strings such as `N/A` are rejected.
- **CSV limits:** use at most 10,000 rows and 20 MB per upload.

## Verification

Run the deployment checks from `deployment/`:

```bash
python -m unittest discover -s tests -v
```

Checks use synthetic inputs only and do not modify model artifacts.
