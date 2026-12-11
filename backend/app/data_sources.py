"""Live data connectors.  Both are free, keyless public APIs.

* Open-Meteo archive (ERA5-based reanalysis) -> weekly weather since sowing
* ISRIC SoilGrids v2 -> topsoil N, pH, organic carbon, clay, sand

Phosphorus and potassium are NOT in SoilGrids: the API returns regional medians and flags them as assumed,
so the user is prompted to enter soil-test values.
"""
from __future__ import annotations

import math
from datetime import date, timedelta

import httpx

TIMEOUT = httpx.Timeout(25.0)
ARCHIVE_LAG_DAYS = 6          # ERA5 reanalysis arrives with a few days of delay
CROP_WEEKS = {"rice": 18, "wheat": 20, "maize": 16, "cotton": 24, "soybean": 15}


class SourceError(RuntimeError):
    pass


def _rh_from_dewpoint(tmin: float, tmax: float) -> float:
    """Fallback RH estimate assuming dew point ~ daily minimum temperature."""
    tm = (tmin + tmax) / 2
    f = lambda t: (17.625 * t) / (243.04 + t)
    return max(15.0, min(98.0, 100 * math.exp(f(tmin) - f(tm))))


def fetch_weekly_weather(lat: float, lon: float, sowing: date, crop: str) -> dict:
    n_weeks = CROP_WEEKS[crop]
    last_avail = date.today() - timedelta(days=ARCHIVE_LAG_DAYS)
    end = min(sowing + timedelta(days=n_weeks * 7 - 1), last_avail)
    if end < sowing + timedelta(days=6):
        raise SourceError("Sowing date is too recent: at least one full week of observed weather is needed.")
    params = dict(latitude=lat, longitude=lon, start_date=sowing.isoformat(), end_date=end.isoformat(), timezone="auto",
                  daily="temperature_2m_max,temperature_2m_min,precipitation_sum,shortwave_radiation_sum,relative_humidity_2m_mean")
    try:
        with httpx.Client(timeout=TIMEOUT) as c:
            r = c.get("https://archive-api.open-meteo.com/v1/archive", params=params)
            if r.status_code == 400:   # RH not offered for this model/version -> retry without it
                params["daily"] = "temperature_2m_max,temperature_2m_min,precipitation_sum,shortwave_radiation_sum"
                r = c.get("https://archive-api.open-meteo.com/v1/archive", params=params)
            r.raise_for_status()
            d = r.json()["daily"]
    except (httpx.HTTPError, KeyError, ValueError) as e:
        raise SourceError(f"Weather service unavailable ({type(e).__name__}). Try again or enter weather manually.") from e

    tmax, tmin, rain, solar = d["temperature_2m_max"], d["temperature_2m_min"], d["precipitation_sum"], d["shortwave_radiation_sum"]
    rh = d.get("relative_humidity_2m_mean")
    out = {k: [] for k in ("tmax", "tmin", "rain", "solar", "rh")}
    for w in range(len(tmax) // 7):
        sl = slice(w * 7, w * 7 + 7)
        if any(v is None for arr in (tmax, tmin, rain, solar) for v in arr[sl]):
            break
        a, b = sum(tmax[sl]) / 7, sum(tmin[sl]) / 7
        out["tmax"].append(round(a, 2)); out["tmin"].append(round(b, 2))
        out["rain"].append(round(sum(rain[sl]), 1)); out["solar"].append(round(sum(solar[sl]) / 7, 2))
        rhv = [v for v in (rh[sl] if rh else []) if v is not None]
        out["rh"].append(round(sum(rhv) / len(rhv), 1) if len(rhv) >= 5 else round(_rh_from_dewpoint(b, a), 1))
    if not out["tmax"]:
        raise SourceError("No complete weeks of weather were returned for this date range.")
    return out


SOIL_SCALE = {"nitrogen": 100.0, "phh2o": 10.0, "soc": 100.0, "clay": 10.0, "sand": 10.0}  # SoilGrids units -> g/kg, pH, %, %, %


def fetch_soil(lat: float, lon: float) -> dict:
    params = [("lon", lon), ("lat", lat), ("value", "mean")] + [("property", p) for p in SOIL_SCALE] + \
             [("depth", d) for d in ("0-5cm", "5-15cm", "15-30cm")]
    try:
        with httpx.Client(timeout=TIMEOUT) as c:
            r = c.get("https://rest.isric.org/soilgrids/v2.0/properties/query", params=params)
            r.raise_for_status()
            layers = r.json()["properties"]["layers"]
    except (httpx.HTTPError, KeyError, ValueError) as e:
        raise SourceError(f"SoilGrids unavailable ({type(e).__name__}). Enter soil-test values manually.") from e
    vals = {}
    for layer in layers:
        xs = [dd["values"]["mean"] for dd in layer["depths"] if dd["values"].get("mean") is not None]
        if xs:
            vals[layer["name"]] = sum(xs) / len(xs) / SOIL_SCALE[layer["name"]]
    if len(vals) < 5:
        raise SourceError("SoilGrids has no data for this point (water, ice or built-up area?).")
    return dict(nitrogen=round(vals["nitrogen"], 2), ph=round(vals["phh2o"], 2), organic_carbon=round(vals["soc"], 2),
                clay=round(vals["clay"], 1), sand=round(vals["sand"], 1),
                phosphorus=14.0, potassium=150.0, assumed=["phosphorus", "potassium"],
                source="ISRIC SoilGrids v2 (0-30 cm mean); P and K are regional medians - replace with soil-test values")
