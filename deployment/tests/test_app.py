import io
import json
import unittest
from pathlib import Path
import pandas as pd
from fastapi.testclient import TestClient

from app.config import MODEL_DIR
from app.main import app
from app.services.model_loader import load_bundle
from app.services.preprocessing import raw_schema
from app.services.preprocessing import prepare_frame
import numpy as np
import xgboost as xgb


class DeploymentChecks(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.lifespan = app.router.lifespan_context(app)
        await self.lifespan.__aenter__()
        self.transport = __import__("httpx").ASGITransport(app=app)
        self.client = __import__("httpx").AsyncClient(transport=self.transport, base_url="http://test")
        await self.client.__aenter__()
        self.bundle = app.state.bundle
        if self.bundle is None:
            raise RuntimeError("Model artifacts did not load")
        row = {name: self.bundle.encoders["medians"].get(name) for name in raw_schema(self.bundle)}
        for name, spec in self.bundle.encoders["categorical"]["categorical"].items():
            row[name] = next(iter(spec["mapping"]))
        self.row = row

    async def asyncTearDown(self):
        await self.client.__aexit__(None, None, None)
        await self.lifespan.__aexit__(None, None, None)

    async def test_health_and_home(self):
        self.assertTrue((await self.client.get("/health")).json()["model_available"])
        page = await self.client.get("/")
        self.assertEqual(page.status_code, 200)
        self.assertIn("/static/js/app.js", page.text)
        self.assertTrue((Path(__file__).resolve().parents[1] / "app/static/js/app.js").is_file())
        self.assertTrue((Path(__file__).resolve().parents[1] / "app/static/css/style.css").is_file())

    async def test_schema_and_template(self):
        schema = (await self.client.get("/api/schema")).json()
        self.assertEqual(schema["feature_count"], 421)
        self.assertEqual(len(schema["features"]), 421)
        fields = {feature["name"]: feature for feature in schema["features"]}
        numeric = next(name for name in fields if name in self.bundle.encoders["medians"])
        self.assertEqual(fields[numeric]["default_value"], self.bundle.encoders["medians"][numeric])
        self.assertTrue(any(feature["section"] == "Chart Measurement Indicators" for feature in fields.values()))
        template = await self.client.get("/api/template.csv")
        self.assertEqual(template.status_code, 200)
        self.assertEqual(list(pd.read_csv(io.BytesIO(template.content), nrows=0).columns), raw_schema(self.bundle))

    async def test_single_prediction(self):
        response = await self.client.post("/api/predict", json=self.row)
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertIn(result["predicted_class"], [0, 1])
        self.assertGreaterEqual(result["deterioration_probability"], 0)
        self.assertLessEqual(result["deterioration_probability"], 1)
        transformed = prepare_frame(pd.DataFrame([self.row]), self.bundle)
        expected = float(self.bundle.booster.predict(
            xgb.DMatrix(transformed, feature_names=self.bundle.feature_names),
            iteration_range=(0, self.bundle.best_iteration + 1),
        )[0])
        self.assertTrue(np.isclose(result["deterioration_probability"], expected, atol=1e-7))

    async def test_csv_prediction_and_download(self):
        content = pd.DataFrame([self.row, self.row]).to_csv(index=False).encode()
        response = await self.client.post("/api/predict/csv", files={"file": ("synthetic.csv", content, "text/csv")})
        self.assertEqual(response.status_code, 200, response.text[:500])
        result = response.json()
        self.assertEqual(result["row_count"], 2)
        self.assertIn("predicted_class", result["columns"])
        self.assertEqual(len(result["results"]), 2)
        self.assertIn("prediction_status", result["columns"])

    async def test_invalid_csv_and_missing_columns(self):
        rejected = await self.client.post("/api/predict/csv", files={"file": ("notes.txt", b"no", "text/plain")})
        self.assertEqual(rejected.status_code, 415)
        missing = dict(self.row)
        missing.pop(raw_schema(self.bundle)[0])
        response = await self.client.post("/api/predict", json=missing)
        self.assertEqual(response.status_code, 422)
        self.assertIn("Missing required columns", response.json()["detail"])

    async def test_model_loaded_once_and_artifacts_unchanged(self):
        names = ["xgboost_best.json", "encoders.joblib", "scaler.joblib", "feature_names.json"]
        before = {name: (MODEL_DIR / name).stat().st_mtime_ns for name in names}
        identity = id(app.state.bundle)
        await self.client.post("/api/predict", json=self.row)
        self.assertEqual(id(app.state.bundle), identity)
        self.assertEqual(before, {name: (MODEL_DIR / name).stat().st_mtime_ns for name in names})
        content = json.loads((MODEL_DIR / "xgboost_best.json").read_text())
        self.assertEqual(content["learner"]["objective"]["name"], "binary:logistic")
        reloaded = load_bundle()
        self.assertEqual(reloaded.booster.num_features(), 421)
        self.assertEqual(reloaded.best_iteration, self.bundle.best_iteration)

if __name__ == "__main__":
    unittest.main()
