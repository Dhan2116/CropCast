"""CropCast API.   Run:  uvicorn backend.app.main:app --reload --port 8000"""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from ml.predictor import CROPS, demo_payload, get_predictor
from ml.simulate import CROP_L

from . import data_sources as ds
from .schemas import Field_, LiveRequest, OptimizeRequest, SoilRequest

app = FastAPI(title="CropCast", version="1.0", description="Multimodal crop-yield forecasting with calibrated uncertainty")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def _payload(f: Field_, weeks: int | None = None) -> dict:
    p = f.model_dump()
    if weeks is not None:
        n = len(p["weather"]["tmax"])
        if not 1 <= weeks <= n:
            raise HTTPException(422, f"weeks must be between 1 and {n}")
        for k in p["weather"]:
            p["weather"][k] = p["weather"][k][:weeks]
        if p.get("satellite"):
            for k in p["satellite"]:
                p["satellite"][k] = p["satellite"][k][:weeks]
    return p


def _guard(fn, *a, **kw):
    try:
        return fn(*a, **kw)
    except ValueError as e:
        raise HTTPException(422, str(e))
    except ds.SourceError as e:
        raise HTTPException(502, str(e))


@app.get("/api/health")
def health():
    get_predictor()
    return {"status": "ok"}


@app.get("/api/model")
def model_card():
    pr = get_predictor()
    return dict(metrics=pr.metrics, crops={c: dict(season_weeks=int(CROP_L[i]), **pr.meta["yield_stats"][c]) for i, c in enumerate(CROPS)},
                static_range=pr.meta["static_range"], blend_weight_deep=pr.w_deep)


@app.get("/api/demo")
def demo(crop: str = Query("rice"), seed: int = Query(0, ge=0, le=500)):
    if crop not in CROPS:
        raise HTTPException(422, f"crop must be one of {CROPS}")
    return demo_payload(crop, seed)


@app.post("/api/predict")
def predict(f: Field_, weeks: int | None = Query(None, description="Use only the first N observed weeks")):
    return _guard(get_predictor().predict, _payload(f, weeks))


@app.post("/api/forecast-path")
def forecast_path(f: Field_, weeks: int | None = None):
    return _guard(get_predictor().forecast_path, _payload(f, weeks))


@app.post("/api/explain")
def explain(f: Field_, weeks: int | None = None):
    return _guard(get_predictor().explain, _payload(f, weeks))


@app.post("/api/optimize")
def optimize(req: OptimizeRequest, weeks: int | None = None):
    f = Field_(**req.model_dump(include=set(Field_.model_fields)))
    return _guard(get_predictor().optimize, _payload(f, weeks), req.crop_price, req.n_cost, req.irr_cost)


@app.post("/api/live/weather")
def live_weather(req: LiveRequest):
    return _guard(ds.fetch_weekly_weather, req.lat, req.lon, req.sowing_date, req.crop)


@app.post("/api/live/soil")
def live_soil(req: SoilRequest):
    return _guard(ds.fetch_soil, req.lat, req.lon)


# ---- serve the built React app (single-container deployment) -------------------------------------------------
DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"
if DIST.exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        f = DIST / path
        return FileResponse(f if f.is_file() else DIST / "index.html")
