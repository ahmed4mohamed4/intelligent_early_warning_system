from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import router
from app.config import DEPLOYMENT_DIR
from app.services.model_loader import load_bundle

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        app.state.bundle = load_bundle()
        logging.getLogger(__name__).info("Model 1 loaded with %d features", len(app.state.bundle.feature_names))
    except Exception as exc:
        app.state.bundle = None
        logging.getLogger(__name__).error("Model 1 unavailable (%s)", type(exc).__name__)
    yield


app = FastAPI(title="Patient Deterioration Prediction", version="1.0.0", lifespan=lifespan)
app.include_router(router)
app.mount("/static", StaticFiles(directory=DEPLOYMENT_DIR / "app" / "static"), name="static")


@app.get("/", include_in_schema=False)
async def home():
    return HTMLResponse((DEPLOYMENT_DIR / "app" / "templates" / "index.html").read_text())
