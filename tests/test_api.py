"""API + model behaviour tests.  Run: pytest -q   (needs trained artefacts in ./models)"""
import copy

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app import data_sources as ds
from backend.app.main import app

client = TestClient(app)
CROPS = ["rice", "wheat", "maize", "cotton", "soybean"]


def demo(crop="rice", seed=1):
    return client.get("/api/demo", params=dict(crop=crop, seed=seed)).json()


def test_health():
    assert client.get("/api/health").json() == {"status": "ok"}


@pytest.mark.parametrize("crop", CROPS)
def test_predict_roundtrip(crop):
    f = demo(crop)
    r = client.post("/api/predict", json=f)
    assert r.status_code == 200, r.text
    j = r.json()
    assert 0 <= j["p10"] <= j["p50"] <= j["p90"]
    assert j["weeks_observed"] == j["season_weeks"] and j["progress"] == pytest.approx(1.0)
    assert j["confidence"] in {"high", "medium", "low"}


def test_interval_coverage_on_fresh_fields():
    hits, n = 0, 0
    for crop in CROPS:
        for seed in range(12):
            f = demo(crop, seed)
            j = client.post("/api/predict", json=f).json()
            hits += j["p10"] <= f["true_yield"] <= j["p90"]; n += 1
    assert 0.65 <= hits / n <= 0.97, f"80% interval covered {hits}/{n}"


def test_early_season_is_less_certain_than_late():
    early, late = [], []
    for seed in range(15):
        f = demo("maize", seed)
        e = client.post("/api/predict", json=f, params={"weeks": 5}).json()
        l = client.post("/api/predict", json=f).json()
        early.append(e["p90"] - e["p10"]); late.append(l["p90"] - l["p10"])
    assert np.mean(early) > np.mean(late)


def test_forecast_path_covers_weeks():
    f = demo("wheat")
    path = client.post("/api/forecast-path", json=f).json()
    assert [p["week"] for p in path] == list(range(4, 21))
    assert all(p["p10"] <= p["p50"] <= p["p90"] for p in path)


def test_missing_satellite_still_works_and_is_wider():
    f = demo("rice", 3)
    with_sat = client.post("/api/predict", json=f).json()
    f2 = copy.deepcopy(f); f2["satellite"] = None
    no_sat = client.post("/api/predict", json=f2).json()
    assert no_sat["satellite_weeks"] == 0 and with_sat["satellite_weeks"] > 0


def test_ndvi_only_is_accepted():
    f = demo("rice", 3); f["satellite"] = {"ndvi": f["satellite"]["ndvi"], "evi": [], "ndwi": []}
    assert client.post("/api/predict", json=f).status_code == 200


def test_explain_flags_missing_nitrogen():
    f = demo("maize", 2)
    f["static"]["n_applied"] = 0; f["static"]["nitrogen"] = 0.3
    ex = client.post("/api/explain", json=f).json()
    names = {d["name"]: d["effect"] for d in ex["drivers"]}
    assert names["Fertiliser nitrogen"] < -0.1
    assert {"Rainfall", "Temperature", "Irrigation", "Soil pH"} <= set(names)


def test_optimizer_responds_to_prices():
    f = demo("rice", 4)
    base = dict(f, crop_price=24000, n_cost=14, irr_cost=45)
    cheap = client.post("/api/optimize", json=base).json()
    dear = client.post("/api/optimize", json=dict(base, n_cost=900, irr_cost=3000)).json()
    assert cheap["best"]["margin"] >= max(max(r) for r in cheap["margin"]) - 1e-6
    assert dear["best"]["n_applied"] <= cheap["best"]["n_applied"]
    assert dear["best"]["irrigation_mm"] <= cheap["best"]["irrigation_mm"]


def test_validation_errors():
    f = demo()
    bad = copy.deepcopy(f); bad["weather"]["rain"] = bad["weather"]["rain"][:-1]
    assert client.post("/api/predict", json=bad).status_code == 422
    assert client.post("/api/predict", json=f, params={"weeks": 99}).status_code == 422
    bad = copy.deepcopy(f); bad["crop"] = "quinoa"
    assert client.post("/api/predict", json=bad).status_code == 422
    assert client.get("/api/demo", params={"crop": "quinoa"}).status_code == 422


def test_live_endpoints_with_stubbed_sources(monkeypatch):
    f = demo("rice")
    stub = {k: v[:8] for k, v in f["weather"].items()}
    monkeypatch.setattr(ds, "fetch_weekly_weather", lambda *a, **k: stub)
    r = client.post("/api/live/weather", json=dict(crop="rice", lat=13, lon=80, sowing_date="2026-06-01"))
    assert r.status_code == 200 and len(r.json()["tmax"]) == 8
    def boom(*a, **k): raise ds.SourceError("down")
    monkeypatch.setattr(ds, "fetch_soil", boom)
    assert client.post("/api/live/soil", json=dict(lat=13, lon=80)).status_code == 502
    p = dict(crop="rice", static=f["static"], weather=stub)
    assert client.post("/api/predict", json=p).json()["weeks_observed"] == 8


def test_model_card():
    j = client.get("/api/model").json()
    assert "by_progress" in j["metrics"] and set(j["crops"]) == set(CROPS)
