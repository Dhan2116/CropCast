"""Inference engine used by the API: prediction, forecast path, driver attribution, optimisation."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch

from .features import gbm_features, truncate
from .model import CropFormer, Norm, forward_np
from .simulate import CROPS, CROP_L, SAT, STATIC, T, WEATHER, simulate

MODELS = Path(__file__).resolve().parent.parent / "models"
SI = {n: i for i, n in enumerate(STATIC)}


def et0_week(tmax, tmin, solar, rh):
    """Weekly reference ET (mm): Jensen-Haise-type radiation/temperature form (same as training data)."""
    tmean = (np.asarray(tmax, float) + np.asarray(tmin, float)) / 2
    d = (0.0252 * tmean + 0.078) * np.asarray(solar, float) / 2.45 * 0.92 * (1.3 - 0.5 * np.asarray(rh, float) / 100)
    return np.clip(d, 0.3, None) * 7


class Predictor:
    def __init__(self, models_dir: Path = MODELS):
        self.meta = json.loads((models_dir / "meta.json").read_text())
        self.metrics = json.loads((models_dir / "metrics.json").read_text())
        self.norm = Norm.from_dict(self.meta["norm"])
        ck = torch.load(models_dir / "cropformer.pt", map_location="cpu", weights_only=False)
        self.deep = CropFormer(**ck["cfg"]); self.deep.load_state_dict(ck["state"]); self.deep.eval()
        torch.set_num_threads(1)
        self.gbm = {q: lgb.Booster(model_file=str(models_dir / f"gbm_q{int(q * 100)}.txt")) for q in (0.1, 0.5, 0.9)}
        self.w_deep = self.meta["w_deep"]
        self.cal_fracs, self.qhat = np.array(self.meta["cal_fracs"]), np.array(self.meta["qhat"])
        self.clim = np.array(self.meta["clim"], dtype=np.float32)
        self.static_mean = np.array(self.meta["static_mean"], dtype=np.float32)

    # ------------------------------------------------------------------ payload -> arrays
    @staticmethod
    def row_from_payload(p: dict) -> dict:
        c = CROPS.index(p["crop"]); L = int(CROP_L[c])
        wx = p["weather"]
        n_obs = min(L, min(len(wx[k]) for k in ("tmax", "tmin", "rain", "solar", "rh")))
        if n_obs < 1:
            raise ValueError("At least one observed week of weather is required.")
        W = np.zeros((T, 6), np.float32); om = np.zeros(T, bool); om[:n_obs] = True
        for j, k in enumerate(["tmax", "tmin", "rain", "solar", "rh"]):
            W[:n_obs, [0, 1, 2, 3, 4][j]] = np.asarray(wx[k][:n_obs], float)
        W[:n_obs, 5] = et0_week(W[:n_obs, 0], W[:n_obs, 1], W[:n_obs, 3], W[:n_obs, 4])
        S = np.zeros((T, 3), np.float32); sm = np.zeros(T, bool)
        sat = p.get("satellite") or {}
        get = lambda k, t: (sat.get(k) or [None] * T)[t] if t < len(sat.get(k) or []) else None
        ok = lambda v: v is not None and np.isfinite(v)
        for t in range(n_obs):
            nd = get("ndvi", t)
            if not ok(nd):
                continue                      # cloudy / missing week: stays masked, never treated as zero
            sm[t] = True; S[t, 0] = nd
            # NDVI is the one index every provider supplies.  If EVI / NDWI are absent, impute them from the
            # canopy relations used when the training data were generated (average water status assumed).
            lai = -np.log(np.clip(1 - (nd - 0.12) / 0.78, 0.02, 1)) / 0.8
            evi, ndwi = get("evi", t), get("ndwi", t)
            S[t, 1] = evi if ok(evi) else 0.08 + 0.70 * (1 - np.exp(-0.45 * lai))
            S[t, 2] = ndwi if ok(ndwi) else -0.15 + 0.5 * 0.85 * (1 - np.exp(-0.5 * lai))
        st = np.array([p["static"][k] for k in STATIC], np.float32)
        return dict(weather=W, sat=S, smask=sm, omask=om, static=st, crop=c)

    @staticmethod
    def stack(rows: list[dict]) -> dict:
        return {k: np.stack([r[k] for r in rows]) for k in ["weather", "sat", "smask", "omask", "static", "crop"]}

    # ------------------------------------------------------------------ core inference
    def _predict(self, b: dict) -> dict:
        zd = forward_np(self.deep, self.norm, b)
        zg = np.sort(np.stack([self.gbm[q].predict(gbm_features(b)[0]) for q in (0.1, 0.5, 0.9)], 1), 1)
        zb = self.w_deep * zd + (1 - self.w_deep) * zg
        L = CROP_L[b["crop"]]
        prog = b["omask"].sum(1) / L
        qh = np.interp(prog, self.cal_fracs, self.qhat)
        lo = self.norm.unz(zb[:, 0] - qh, b["crop"]); hi = self.norm.unz(zb[:, 2] + qh, b["crop"])
        med = self.norm.unz(zb[:, 1], b["crop"])
        return dict(p50=np.maximum(med, 0), p10=np.maximum(lo, 0), p90=np.maximum(hi, 0), progress=prog,
                    deep=self.norm.unz(zd[:, 1], b["crop"]), gbm=self.norm.unz(zg[:, 1], b["crop"]))

    def predict(self, p: dict) -> dict:
        row = self.row_from_payload(p); b = self.stack([row]); r = self._predict(b)
        crop = p["crop"]; ys = self.meta["yield_stats"][crop]
        p50 = float(r["p50"][0])
        spread = abs(float(r["deep"][0] - r["gbm"][0]))
        width = float(r["p90"][0] - r["p10"][0])
        rel = width / max(p50, 0.3)
        conf = "high" if rel < 0.35 and spread < 0.35 else "medium" if rel < 0.7 else "low"
        return dict(
            crop=crop, weeks_observed=int(row["omask"].sum()), season_weeks=int(CROP_L[row["crop"]]),
            progress=float(r["progress"][0]), satellite_weeks=int(row["smask"].sum()),
            p10=float(r["p10"][0]), p50=p50, p90=float(r["p90"][0]),
            benchmark=ys, vs_benchmark_pct=100 * (p50 / ys["mean"] - 1),
            models=dict(deep=float(r["deep"][0]), gbm=float(r["gbm"][0])), confidence=conf,
        )

    def forecast_path(self, p: dict) -> list[dict]:
        """How the forecast would have looked at each earlier point in the season."""
        row = self.row_from_payload(p); n_obs = int(row["omask"].sum()); L = int(CROP_L[row["crop"]])
        weeks = list(range(max(2, min(4, n_obs)), n_obs + 1))
        rows = []
        for k in weeks:
            r = {kk: (v.copy() if isinstance(v, np.ndarray) else v) for kk, v in row.items()}
            keep = np.arange(T) < k
            r["omask"] &= keep; r["smask"] &= keep
            r["weather"] = r["weather"] * r["omask"][:, None]; r["sat"] = r["sat"] * r["smask"][:, None]
            rows.append(r)
        out = self._predict(self.stack(rows))
        return [dict(week=int(k), progress=float(k / L), p10=float(out["p10"][i]), p50=float(out["p50"][i]), p90=float(out["p90"][i]))
                for i, k in enumerate(weeks)]

    # ------------------------------------------------------------------ explanations
    def explain(self, p: dict) -> dict:
        """Counterfactual attribution: change in forecast when a factor is set to the crop's typical value."""
        row = self.row_from_payload(p); c = row["crop"]; n_obs = int(row["omask"].sum()); L = int(CROP_L[c])
        rows = [row]; meta = []
        sm = self.static_mean[c]

        def with_static(idx):
            r = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in row.items()}
            r["static"][idx] = sm[idx]; return r

        groups = [("Location", ["lat", "lon"], "location"), ("Soil nitrogen", ["nitrogen"], "soil"),
                  ("Soil phosphorus", ["phosphorus"], "soil"), ("Soil potassium", ["potassium"], "soil"),
                  ("Soil pH", ["ph"], "soil"), ("Organic carbon", ["organic_carbon"], "soil"),
                  ("Soil texture", ["clay", "sand"], "soil"), ("Fertiliser nitrogen", ["n_applied"], "management"),
                  ("Irrigation", ["irrigation_mm"], "management")]
        for name, keys, kind in groups:
            rows.append(with_static([SI[k] for k in keys]))
            cur = ", ".join(f"{p['static'][k]:.1f}" for k in keys); typ = ", ".join(f"{sm[SI[k]]:.1f}" for k in keys)
            meta.append(dict(name=name, kind=kind, value=cur, typical=typ))

        def with_weather(chs, weeks=None):
            r = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in row.items()}
            wk = np.arange(T) < n_obs if weeks is None else weeks & (np.arange(T) < n_obs)
            for ch in chs:
                r["weather"][wk, ch] = self.clim[c][wk, ch]
            r["weather"][:n_obs, 5] = et0_week(r["weather"][:n_obs, 0], r["weather"][:n_obs, 1], r["weather"][:n_obs, 3], r["weather"][:n_obs, 4])
            return r

        obs = row["weather"][:n_obs]; cl = self.clim[c][:n_obs]
        for name, chs, unit, f in [("Temperature", [0, 1], "°C mean", lambda a: (a[:, 0] + a[:, 1]).mean() / 2),
                                   ("Rainfall", [2], "mm total", lambda a: a[:, 2].sum()),
                                   ("Sunlight", [3], "MJ/m²/d", lambda a: a[:, 3].mean()),
                                   ("Humidity", [4], "% mean", lambda a: a[:, 4].mean())]:
            rows.append(with_weather(chs))
            meta.append(dict(name=name, kind="weather", value=f"{f(obs):.1f} {unit}", typical=f"{f(cl):.1f}"))
        stage = (np.arange(T) + 0.5) / L
        for name, a, b in [("Early growth weather", 0, .4), ("Flowering-window weather", .4, .7), ("Grain-fill weather", .7, 1.01)]:
            ph = (stage >= a) & (stage < b) & (np.arange(T) < n_obs)
            if ph.any():
                rows.append(with_weather([0, 1, 2, 3, 4], ph))
                meta.append(dict(name=name, kind="timing", value=f"{int(ph.sum())} wk observed", typical="crop-typical season"))
        out = self._predict(self.stack(rows))["p50"]
        base = float(out[0])
        drivers = [dict(**m, effect=float(base - out[i + 1])) for i, m in enumerate(meta)]
        return dict(baseline_p50=base, drivers=drivers)

    # ------------------------------------------------------------------ management optimiser
    def optimize(self, p: dict, crop_price: float, n_cost: float, irr_cost: float, n_steps: int = 13, i_steps: int = 8) -> dict:
        """Grid-search total N and irrigation; maximise margin = price*yield - costs."""
        rng = self.meta["static_range"]
        n_vals = np.linspace(0, min(rng["n_applied"][1], 320), n_steps)
        i_vals = np.linspace(0, min(rng["irrigation_mm"][1], 700), i_steps)
        row = self.row_from_payload(p); rows = []
        for iv in i_vals:
            for nv in n_vals:
                r = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in row.items()}
                r["static"][SI["n_applied"]] = nv; r["static"][SI["irrigation_mm"]] = iv; rows.append(r)
        o = self._predict(self.stack(rows))
        y = o["p50"].reshape(i_steps, n_steps); lo = o["p10"].reshape(i_steps, n_steps); hi = o["p90"].reshape(i_steps, n_steps)
        margin = crop_price * y - n_cost * n_vals[None, :] - irr_cost * i_vals[:, None]
        k = np.unravel_index(np.argmax(margin), margin.shape)
        cur_n = p["static"]["n_applied"]; cur_i = p["static"]["irrigation_mm"]
        cur = self.predict(p)["p50"]
        cur_margin = crop_price * cur - n_cost * cur_n - irr_cost * cur_i
        return dict(
            n_values=n_vals.tolist(), irrigation_values=i_vals.tolist(), yield_p50=y.tolist(), yield_p10=lo.tolist(), yield_p90=hi.tolist(),
            margin=margin.tolist(),
            best=dict(n_applied=float(n_vals[k[1]]), irrigation_mm=float(i_vals[k[0]]), yield_p50=float(y[k]), margin=float(margin[k])),
            current=dict(n_applied=cur_n, irrigation_mm=cur_i, yield_p50=float(cur), margin=float(cur_margin)),
        )


@lru_cache(maxsize=1)
def get_predictor() -> Predictor:
    return Predictor()


# ---------------------------------------------------------------------------- demo fields
def demo_payload(crop: str, seed: int = 0) -> dict:
    """A fresh simulated field-season (unseen by the model) with its simulated true yield."""
    d = simulate(600, 90_000 + seed * 17)
    idx = np.where(d["crop"] == CROPS.index(crop))[0]
    i = int(idx[seed % len(idx)]); L = int(CROP_L[d["crop"][i]])
    w = d["weather"][i, :L]
    sat = {k: [float(d["sat"][i, t, j]) if d["smask"][i, t] else None for t in range(L)] for j, k in enumerate(SAT)}
    return dict(
        crop=crop, static={k: float(d["static"][i, j]) for j, k in enumerate(STATIC)},
        weather={k: [float(x) for x in w[:, j]] for j, k in enumerate(WEATHER[:5])},
        satellite=sat, true_yield=float(d["y"][i]),
    )
