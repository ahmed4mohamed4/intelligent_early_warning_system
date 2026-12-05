from __future__ import annotations

import io
import logging

import pandas as pd
from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from fastapi.responses import Response

from app.config import DISCLAIMER, MAX_CSV_COLUMNS, MAX_CSV_ROWS, MAX_UPLOAD_BYTES
from app.schemas.prediction import PatientInput
from app.services.prediction import predict_frame, result_dict
from app.services.preprocessing import InputError, raw_schema

logger = logging.getLogger(__name__)
router = APIRouter()


def bundle_from(request: Request):
    bundle = getattr(request.app.state, "bundle", None)
    if bundle is None:
        raise HTTPException(503, detail="The Model 1 artifacts are unavailable. See the deployment README.")
    return bundle


@router.get("/health")
async def health(request: Request):
    bundle = getattr(request.app.state, "bundle", None)
    return {"status": "ok" if bundle else "degraded", "model_available": bundle is not None,
            "model": "Patient Deterioration Prediction" if bundle else None}


@router.get("/api/schema")
async def schema(request: Request):
    bundle = bundle_from(request)
    categorical = bundle.encoders["categorical"]["categorical"]
    items = []
    for name in raw_schema(bundle):
        category = name in categorical
        if name in categorical or name in {"age", "hours_hosp_to_icu", "icu_stay_number"}:
            section = "Patient and Admission"
        elif name.startswith("chart_") and name.endswith("_measured"):
            section = "Chart Measurement Indicators"
        elif name.startswith("chart_"):
            section = "Chart Measurements"
        elif name.startswith("lab_") and name.endswith("_measured"):
            section = "Laboratory Measurement Indicators"
        elif name.startswith("lab_"):
            section = "Laboratory Results"
        elif name.startswith("in_"):
            section = "Intake Measurements"
        elif name.startswith("out_"):
            section = "Output Measurements"
        elif name.startswith("proc_"):
            section = "Procedure Indicators"
        else:
            section = "Other Model Features"
        default_value = None
        if category:
            spec = categorical[name]
            if spec["encoding"] == "frequency" and spec["mapping"]:
                default_value = max(spec["mapping"], key=spec["mapping"].get)
        else:
            default_value = bundle.encoders["medians"].get(name)
        items.append({"name": name, "type": "categorical" if category else "number", "required": True,
                      "allow_missing": True, "section": section,
                      "options": sorted(categorical[name]["mapping"]) if category else None,
                      "default_value": default_value,
                      "unit": None, "description": "Model input feature from the saved Model 1 hourly feature pipeline."})
    return {"model": "Patient Deterioration Prediction", "target": bundle.pipeline_report.get("target_definition"),
            "prediction_horizon_hours": 6, "features": items, "feature_count": len(items),
            "input_contract": "One already aggregated Model 1 hourly feature row. No raw event data aggregation is performed by this app.",
            "disclaimer": DISCLAIMER}


@router.get("/api/template.csv")
async def template(request: Request):
    columns = raw_schema(bundle_from(request))
    content = pd.DataFrame(columns=columns).to_csv(index=False).encode("utf-8")
    return Response(content=content, media_type="text/csv",
                    headers={"Content-Disposition": "attachment; filename=model1_input_template.csv"})


@router.post("/api/predict")
async def predict(request: Request):
    bundle = bundle_from(request)
    try:
        payload = await request.json()
        if not isinstance(payload, dict):
            raise InputError("Request body must be a JSON object containing one patient row.")
        payload = PatientInput.model_validate(payload).model_dump()
        frame = pd.DataFrame([payload])
        classes, probabilities = predict_frame(frame, bundle)
        return result_dict(classes[0], probabilities[0])
    except InputError as exc:
        raise HTTPException(422, detail=str(exc)) from exc
    except Exception as exc:
        logger.warning("Single prediction failed (%s)", type(exc).__name__)
        raise HTTPException(422, detail="The patient row could not be processed. Check the input schema and values.") from exc


@router.post("/api/predict/csv")
async def predict_csv(request: Request, file: UploadFile = File(...)):
    bundle = bundle_from(request)
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(415, detail="Upload a .csv file.")
    body = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(body) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, detail="CSV exceeds the 20 MB upload limit.")
    if not body:
        raise HTTPException(422, detail="CSV file is empty.")
    try:
        frame = pd.read_csv(io.BytesIO(body), low_memory=False)
    except Exception as exc:
        raise HTTPException(422, detail="CSV could not be parsed. Check its delimiter, quoting, and encoding.") from exc
    if len(frame) == 0:
        raise HTTPException(422, detail="CSV must contain at least one patient row.")
    if len(frame) > MAX_CSV_ROWS:
        raise HTTPException(413, detail=f"CSV exceeds the {MAX_CSV_ROWS:,} row limit.")
    if len(frame.columns) > MAX_CSV_COLUMNS:
        raise HTTPException(413, detail="CSV contains too many columns.")
    try:
        classes, probabilities = predict_frame(frame, bundle)
    except InputError as exc:
        raise HTTPException(422, detail=str(exc)) from exc
    except Exception as exc:
        logger.warning("Batch prediction failed (%s)", type(exc).__name__)
        raise HTTPException(422, detail="One or more rows could not be processed. No partial predictions were returned.") from exc
    results = frame.copy()
    results["predicted_class"] = classes
    results["predicted_label"] = [result_dict(c, p)["predicted_label"] for c, p in zip(classes, probabilities)]
    results["deterioration_probability"] = probabilities
    results["prediction_status"] = "predicted"
    return {"row_count": len(results), "positive_count": int((classes == 1).sum()),
            "negative_count": int((classes == 0).sum()), "columns": list(results.columns),
            "results": results.astype(object).where(pd.notna(results), None).to_dict(orient="records")}
