
from __future__ import annotations

import numpy as np

T = 24  # weekly steps in the season grid; crops shorter than T are masked after harvest

CROPS = ["rice", "wheat", "maize", "cotton", "soybean"]
WEATHER = ["tmax", "tmin", "rain", "solar", "rh", "et0"]
SAT = ["ndvi", "evi", "ndwi"]
STATIC = [
    "lat", "lon", "nitrogen", "phosphorus", "potassium", "ph",
    "organic_carbon", "clay", "sand", "n_applied", "irrigation_mm",
]

# yp: attainable yield t/ha | L: season weeks | topt/tw: photosynthesis optimum & width (C)
# theat/tcold: flowering heat / cold thresholds | ndem: N demand kg/ha | pcrit/kcrit: soil test sufficiency
# ph: (optimum, tolerance) | lmax: peak LAI | rue: g biomass per MJ PAR | kcmax: peak crop coefficient
CROP_PARAMS = {
    "rice":    dict(L=18, yp=6.8, topt=28, tw=7, theat=35, tcold=15, ndem=120, pcrit=12, kcrit=110,
                    ph=(6.3, 1.2), lmax=5.0, rue=2.6, kcmax=1.20, ponding=60, extra=18, kharif=True, mu_n=110, irr=450),
    "wheat":   dict(L=20, yp=5.8, topt=20, tw=6, theat=32, tcold=2, ndem=120, pcrit=10, kcrit=100,
                    ph=(6.9, 1.1), lmax=5.5, rue=2.8, kcmax=1.15, ponding=0, extra=0, kharif=False, mu_n=120, irr=340),
    "maize":   dict(L=16, yp=8.2, topt=27, tw=7, theat=36, tcold=8, ndem=150, pcrit=14, kcrit=120,
                    ph=(6.5, 1.0), lmax=4.8, rue=3.3, kcmax=1.20, ponding=0, extra=0, kharif=True, mu_n=140, irr=120),
    "cotton":  dict(L=24, yp=3.2, topt=29, tw=7, theat=38, tcold=12, ndem=110, pcrit=11, kcrit=130,
                    ph=(7.0, 1.2), lmax=4.0, rue=1.9, kcmax=1.15, ponding=0, extra=0, kharif=True, mu_n=100, irr=160),
    "soybean": dict(L=15, yp=3.3, topt=26, tw=6, theat=35, tcold=10, ndem=140, pcrit=10, kcrit=100,
                    ph=(6.5, 0.9), lmax=4.2, rue=1.8, kcmax=1.10, ponding=0, extra=0, kharif=True, mu_n=25, irr=40),
}
CROP_L = np.array([CROP_PARAMS[c]["L"] for c in CROPS])


def _region_effects(region: np.ndarray, lat: np.ndarray):
    """Deterministic per-grid-cell climate / soil character (stable across calls)."""
    uniq, inv = np.unique(region, return_inverse=True)
    wet = np.empty(len(uniq)); clay = np.empty(len(uniq)); sand = np.empty(len(uniq)); oc = np.empty(len(uniq))
    for i, r in enumerate(uniq):
        g = np.random.default_rng(int(r) * 7919 + 13)
        lon_c = (int(r) % 100) * 2 + 1
        base_wet = np.clip((lon_c - 69) / 25 * 0.8 + 0.1, 0, 1)
        wet[i] = np.clip(base_wet + g.normal(0, 0.15), 0.05, 0.98)
        clay[i] = np.clip(g.normal(28, 10), 8, 55)
        sand[i] = np.clip(g.normal(35, 12), 8, 75)
        oc[i] = np.clip(g.normal(0.9, 0.35), 0.3, 2.2)
    return wet[inv], clay[inv], sand[inv], oc[inv]


def simulate(n: int, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    lat = rng.uniform(8, 32, n)
    lon = rng.uniform(69, 94, n)
    region = (np.floor(lat / 2) * 100 + np.floor(lon / 2)).astype(int)
    wet, r_clay, r_sand, r_oc = _region_effects(region, lat)

    # ---- crop choice depends on climate -------------------------------------------------
    w_rice = 0.3 + 2.2 * wet
    w_wheat = 0.3 + 2.0 * (lat > 21) * (1 - 0.5 * wet)
    w_maize = np.full(n, 1.0)
    w_cotton = 0.2 + 1.8 * (1 - wet) * (lat < 26)
    w_soy = 0.2 + 1.4 * (np.abs(wet - 0.5) < 0.25)
    probs = np.stack([w_rice, w_wheat, w_maize, w_cotton, w_soy], 1)
    probs /= probs.sum(1, keepdims=True)
    crop = np.array([rng.choice(5, p=p) for p in probs])
    P = {k: np.array([CROP_PARAMS[c][k] for c in CROPS])[crop] for k in
         ["L", "yp", "topt", "tw", "theat", "tcold", "ndem", "pcrit", "kcrit", "lmax", "rue", "kcmax", "ponding", "extra", "mu_n", "irr"]}
    ph_opt = np.array([CROP_PARAMS[c]["ph"][0] for c in CROPS])[crop]
    ph_tol = np.array([CROP_PARAMS[c]["ph"][1] for c in CROPS])[crop]
    kharif = np.array([CROP_PARAMS[c]["kharif"] for c in CROPS])[crop]
    L = P["L"].astype(int)

    W = np.arange(T)[None, :]
    valid = W < L[:, None]
    s = np.clip((W + 0.5) / L[:, None], 0, 1.2)  # season progress fraction per week

    # ---- weather -------------------------------------------------------------------------
    year_anom = rng.normal(0, 1.3, n)[:, None]
    ar = np.zeros((n, T)); e = rng.normal(0, 1.4, (n, T))
    for t in range(1, T):
        ar[:, t] = 0.6 * ar[:, t - 1] + e[:, t]
    heatwave = (rng.random(n) < 0.14)[:, None] & (np.abs(W - rng.integers(4, 14, n)[:, None]) <= 1)
    tmax0_k = 31.5 - 0.12 * (lat - 8) + 3.5 * (1 - wet)
    tmax_k = tmax0_k[:, None] + 2.5 * np.exp(-5 * s) - 3.2 * np.sin(np.pi * np.clip(s, 0, 1)) * wet[:, None]
    tmax_r = (26 - 0.35 * (lat - 8))[:, None] + 9 * np.clip(s, 0, 1) ** 1.3
    tmax = np.where(kharif[:, None], tmax_k, tmax_r) + year_anom + ar + 5 * heatwave
    dtr = np.where(kharif, 8 + 4 * (1 - wet), 13.0)[:, None] + rng.normal(0, 1, (n, 1))
    tmin = tmax - dtr + 1.5 * heatwave

    year_rain = np.exp(rng.normal(0, 0.35, n))[:, None]
    shape = 0.5 + np.sin(np.pi * np.clip(s * 0.9 + 0.05, 0, 1))
    rm_k = (10 + 110 * wet)[:, None] * shape
    brk = (rng.random(n) < 0.3)[:, None] & (np.abs(W - rng.integers(5, 13, n)[:, None]) <= 1)
    rain_k = rm_k * year_rain * rng.gamma(1.2, 1 / 1.2, (n, T)) * np.where(brk, 0.2, 1.0)
    rain_r = (1 + 6 * wet)[:, None] * year_rain * rng.gamma(0.5, 2.0, (n, T))
    rain = np.where(kharif[:, None], rain_k, rain_r)
    cloud = rain / (rain + 50)

    solar = np.where(kharif[:, None], 21.0, 14.0 + 5 * np.clip(s, 0, 1)) - 9 * cloud + rng.normal(0, 1.2, (n, T))
    solar = np.clip(solar, 5, 28)
    rh = np.clip(40 + 50 * cloud + np.where(kharif[:, None], 10 * wet[:, None], 0) + rng.normal(0, 5, (n, T)), 15, 98)
    tmean = (tmax + tmin) / 2
    et0_d = (0.0252 * tmean + 0.078) * solar / 2.45 * 0.92 * (1.3 - 0.5 * rh / 100)  # Jensen-Haise-type, mm/day
    et0 = np.clip(et0_d, 0.3, None) * 7

    # ---- soil + management ---------------------------------------------------------------
    clay = np.clip(r_clay + rng.normal(0, 6, n), 5, 60)
    sand = np.clip(r_sand + rng.normal(0, 8, n), 5, 85)
    sand = np.minimum(sand, 95 - clay)
    oc = np.clip(r_oc * np.exp(rng.normal(0, 0.3, n)), 0.2, 3.0)
    nitrogen = np.clip(0.9 * oc * (1 + rng.normal(0, 0.12, n)), 0.2, 2.8)  # total N g/kg
    ph = np.clip(8.0 - 1.9 * wet + rng.normal(0, 0.4, n), 4.5, 8.9)
    phosphorus = np.clip(np.exp(rng.normal(np.log(14), 0.6, n)), 3, 60)    # Olsen P mg/kg
    potassium = np.clip(np.exp(rng.normal(np.log(150), 0.45, n)) + 0.8 * clay, 50, 450)
    n_applied = np.clip(rng.normal(P["mu_n"], 45), 0, 320)
    irr_total = np.clip(P["irr"] * (1.25 - 0.5 * wet) * np.exp(rng.normal(0, 0.35, n)), 0, 800)
    p_rainfed = np.array([0.10, 0.08, 0.25, 0.25, 0.30])[crop]
    irr_total = np.where(rng.random(n) < p_rainfed, 0.0, irr_total)  # rainfed fields

    # ---- crop growth loop ----------------------------------------------------------------
    kc = np.stack([np.interp(s[i], [0, .2, .45, .75, 1.2], [.4, .4, P["kcmax"][i], P["kcmax"][i], .6]) for i in range(n)])
    irr_w = irr_total[:, None] * (kc * valid) / np.maximum((kc * valid).sum(1, keepdims=True), 1e-6)
    awc = np.clip(0.05 + 0.0010 * clay + 0.0104 * oc - 0.00025 * sand, 0.06, 0.20)
    cap = awc * 800 + P["ponding"]
    runoff = 0.10 + 0.002 * clay
    eff_rain = rain * (1 - runoff[:, None]) - np.maximum(rain - 100, 0) * 0.3

    n_supply = 78 * nitrogen + 0.55 * n_applied + np.where(crop == 4, 70, 0)
    r = n_supply / P["ndem"]
    f_n = np.clip((1 - np.exp(-2.2 * r)) / (1 - np.exp(-2.2 * 1.4)), 0.05, 1)
    f_p = np.clip(phosphorus / P["pcrit"], 0.05, 1) ** 0.35
    f_k = np.clip(potassium / P["kcrit"], 0.05, 1) ** 0.25
    f_ph = np.clip(np.exp(-0.5 * ((ph - ph_opt) / (ph_tol * 1.3)) ** 2), 0.4, 1)
    f_nut = f_n * (0.5 + 0.5 * f_p) * (0.6 + 0.4 * f_k) * f_ph

    soil_w = 0.6 * cap
    G = f_nut ** 0.5
    ws_ema = np.ones(n)
    B = np.zeros(n); B_pot = np.zeros(n)
    stage_k = np.where(s < 0.4, 0.6, np.where(s < 0.7, 1.4, 1.0))
    water_pen = np.zeros(n); heat_pen = np.zeros(n)
    lai_hist = np.zeros((n, T)); ws_hist = np.ones((n, T)); wsema_hist = np.ones((n, T))
    for t in range(T):
        act = valid[:, t]
        soil_w = np.minimum(cap, soil_w + eff_rain[:, t] + irr_w[:, t])
        demand = kc[:, t] * et0[:, t] + P["extra"]
        actual = np.minimum(soil_w, demand)
        ws = np.where(act, actual / np.maximum(demand, 1e-6), 1.0)
        soil_w = np.where(act, soil_w - actual, soil_w)
        G = np.where(act, 0.65 * G + 0.35 * ws * f_nut ** 0.7, G)
        ws_ema = np.where(act, 0.6 * ws_ema + 0.4 * ws, ws_ema)
        lai_pot = P["lmax"] * np.exp(-((s[:, t] - 0.55) / 0.27) ** 2)
        lai = lai_pot * G
        f_t = np.exp(-(((tmean[:, t] - P["topt"]) / P["tw"]) ** 2))
        par = 0.48 * solar[:, t] * 7
        B += np.where(act, P["rue"] * par * (1 - np.exp(-0.65 * lai)) * f_t * (0.4 + 0.6 * ws), 0)
        B_pot += np.where(act, P["rue"] * par * (1 - np.exp(-0.65 * lai_pot)) * f_t, 0)
        water_pen += np.where(act, stage_k[:, t] * (1 - ws) / L, 0)
        flower = (s[:, t] >= 0.4) & (s[:, t] < 0.7)
        hs = np.maximum(0, tmax[:, t] - P["theat"]) / 8 + np.maximum(0, P["tcold"] - tmin[:, t]) / 8
        heat_pen += np.where(act & flower, hs, 0)
        lai_hist[:, t] = lai; ws_hist[:, t] = ws; wsema_hist[:, t] = ws_ema

    # calibrate "attainable" biomass per crop so potential-like seasons hit yp
    ref = np.ones(n)
    for c in range(5):
        m = crop == c
        if m.any():
            ref[m] = np.percentile(B_pot[m], 90)
    y_base = P["yp"] * B / ref
    y = y_base * np.exp(-2.5 * water_pen) * np.exp(-0.40 * heat_pen)
    y = np.minimum(y, 1.15 * P["yp"])
    shock = np.where(rng.random(n) < 0.05, rng.uniform(0.7, 0.9, n), 1.0)  # pests / lodging, unobservable
    y = y * shock * np.exp(rng.normal(0, 0.04, n))
    y = np.clip(y, 0.05, None)

    # ---- satellite series (cloud-gapped) -------------------------------------------------
    bias = rng.normal(0, 0.02, (n, 1))
    ndvi = np.clip(0.12 + 0.78 * (1 - np.exp(-0.8 * lai_hist)) + rng.normal(0, 0.025, (n, T)) + bias, -0.1, 0.95)
    evi = np.clip(0.08 + 0.70 * (1 - np.exp(-0.45 * lai_hist)) + rng.normal(0, 0.03, (n, T)), -0.1, 0.9)
    ndwi = -0.15 + 0.5 * wsema_hist * (1 - np.exp(-0.5 * lai_hist)) + rng.normal(0, 0.03, (n, T))
    p_cloud = np.clip(0.05 + 0.75 * cloud, 0, 0.92)
    smask = (rng.random((n, T)) > p_cloud) & valid
    smask[rng.random(n) < 0.08] = False  # some fields have no usable imagery at all
    sat = np.stack([ndvi, evi, ndwi], -1) * smask[..., None]

    weather = np.stack([tmax, tmin, rain, solar, rh, et0], -1) * valid[..., None]
    static = np.stack([lat, lon, nitrogen, phosphorus, potassium, ph, oc, clay, sand, n_applied, irr_total], 1)
    return dict(
        weather=weather.astype(np.float32), sat=sat.astype(np.float32), smask=smask,
        omask=valid, static=static.astype(np.float32), crop=crop.astype(np.int64),
        y=y.astype(np.float32), region=region,
        # latent diagnostics (never used as model inputs; used to validate explanations)
        lat_water_pen=water_pen.astype(np.float32), lat_heat_pen=heat_pen.astype(np.float32), lat_f_nut=f_nut.astype(np.float32),
    )


if __name__ == "__main__":
    d = simulate(4000, 1)
    for c, name in enumerate(CROPS):
        m = d["crop"] == c
        print(f"{name:8s} n={m.sum():5d} yield mean={d['y'][m].mean():.2f} sd={d['y'][m].std():.2f} "
              f"p5={np.percentile(d['y'][m], 5):.2f} p95={np.percentile(d['y'][m], 95):.2f}")
