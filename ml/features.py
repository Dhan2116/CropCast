"""Feature engineering shared by training and serving (the GBM branch + helpers)."""
from __future__ import annotations

import numpy as np

from .simulate import CROP_L, STATIC, T, WEATHER

PHASES = [("veg", 0.0, 0.4), ("flower", 0.4, 0.7), ("fill", 0.7, 1.01)]
TOPT = None  # filled lazily to avoid import cycles


def truncate(batch: dict, frac: np.ndarray | float) -> dict:
    """Keep only the first `frac` of each crop's season (early-season forecasting).

    `frac` may be a scalar or per-sample array.  Weeks after the cutoff are masked out for
    weather AND satellite, exactly what a mid-season request looks like in production.
    """
    L = CROP_L[batch["crop"]]
    frac = np.broadcast_to(np.asarray(frac, dtype=float), L.shape)
    cutoff = np.maximum(1, np.ceil(frac * L - 1e-9)).astype(int)
    keep = np.arange(T)[None, :] < cutoff[:, None]
    out = dict(batch)
    out["omask"] = batch["omask"] & keep
    out["smask"] = batch["smask"] & keep
    out["weather"] = batch["weather"] * out["omask"][..., None]
    out["sat"] = batch["sat"] * out["smask"][..., None]
    return out


def _masked_mean(x, m):
    cnt = m.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        v = (x * m).sum(1) / cnt
    return np.where(cnt > 0, v, np.nan)


def _masked_sum(x, m):
    return np.where(m.sum(1) > 0, (x * m).sum(1), np.nan)


def gbm_features(batch: dict) -> tuple[np.ndarray, list[str]]:
    """Hand-built agronomic features from the observed part of the season."""
    W, S = batch["weather"], batch["sat"]
    om, sm = batch["omask"], batch["smask"]
    crop = batch["crop"]
    n = len(crop)
    L = CROP_L[crop]
    stage = (np.arange(T)[None, :] + 0.5) / L[:, None]
    cols, names = [], []

    def add(name, v):
        cols.append(np.asarray(v, dtype=np.float32)); names.append(name)

    add("crop", crop)
    add("progress", om.sum(1) / L)
    for i, nm in enumerate(STATIC):
        add(f"s_{nm}", batch["static"][:, i])

    for j, nm in enumerate(WEATHER):
        x = W[..., j]
        add(f"w_{nm}_mean", _masked_mean(x, om))
        for pn, a, b in PHASES:
            m = om & (stage >= a) & (stage < b)
            add(f"w_{nm}_{pn}", _masked_mean(x, m))
    tmax, tmin, rain, solar, rh, et0 = (W[..., k] for k in range(6))
    tmean = (tmax + tmin) / 2
    add("rain_total", _masked_sum(rain, om))
    add("et0_total", _masked_sum(et0, om))
    add("water_balance", _masked_sum(rain + batch["static"][:, [10]] / np.maximum(om.sum(1, keepdims=True), 1) - et0, om))
    add("gdd", _masked_sum(np.maximum(tmean - 10, 0) * 7, om))
    flow = om & (stage >= 0.4) & (stage < 0.7)
    add("heat_flower", _masked_sum(np.maximum(tmax - 34, 0), flow))
    add("dry_weeks", _masked_sum((rain < 5).astype(float), om))
    add("max_tmax", np.where(om.sum(1) > 0, np.where(om, tmax, -99).max(1), np.nan))

    ndvi, evi, ndwi = S[..., 0], S[..., 1], S[..., 2]
    add("ndvi_max", np.where(sm.sum(1) > 0, np.where(sm, ndvi, -9).max(1), np.nan))
    add("ndvi_mean", _masked_mean(ndvi, sm))
    add("ndvi_sum", _masked_sum(ndvi, sm))
    last_idx = np.where(sm.any(1), T - 1 - np.argmax(sm[:, ::-1], 1), 0)
    add("ndvi_last", np.where(sm.any(1), ndvi[np.arange(n), last_idx], np.nan))
    add("ndvi_last_week", np.where(sm.any(1), last_idx / L, np.nan))
    add("evi_max", np.where(sm.sum(1) > 0, np.where(sm, evi, -9).max(1), np.nan))
    add("ndwi_mean", _masked_mean(ndwi, sm))
    add("ndwi_min", np.where(sm.sum(1) > 0, np.where(sm, ndwi, 9).min(1), np.nan))
    add("sat_obs", sm.sum(1))
    return np.stack(cols, 1), names


def feature_subsets(names: list[str]) -> dict[str, list[int]]:
    """Index sets for the modality ablation study."""
    def pick(pred):
        return [i for i, n in enumerate(names) if pred(n)]
    base = lambda n: n in ("crop", "progress")
    soil = lambda n: n.startswith("s_") and n[2:] in ("nitrogen", "phosphorus", "potassium", "ph", "organic_carbon", "clay", "sand")
    mgmt = lambda n: n in ("s_n_applied", "s_irrigation_mm")
    geo = lambda n: n in ("s_lat", "s_lon")
    wx = lambda n: n.startswith("w_") or n in ("rain_total", "et0_total", "water_balance", "gdd", "heat_flower", "dry_weeks", "max_tmax")
    sat = lambda n: n.startswith(("ndvi", "evi", "ndwi", "sat_"))
    return {
        "weather only": pick(lambda n: base(n) or geo(n) or wx(n)),
        "soil + management only": pick(lambda n: base(n) or geo(n) or soil(n) or mgmt(n)),
        "weather + soil + management": pick(lambda n: base(n) or geo(n) or wx(n) or soil(n) or mgmt(n)),
        "satellite only": pick(lambda n: base(n) or geo(n) or sat(n)),
        "all modalities": list(range(len(names))),
    }
