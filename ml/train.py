"""
Train the CropCast ensemble:  CropFormer (deep, multimodal)  +  LightGBM (agronomic features)
-> weighted blend -> conformalised quantile intervals.

    python -m ml.train                  # simulated data, ~10 min on one CPU core
    python -m ml.train --data real.npz  # your own data (same keys as ml.simulate.simulate)
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch

from .features import feature_subsets, gbm_features, truncate
from .model import CropFormer, Norm, forward_np, pinball
from .simulate import CROPS, CROP_L, CROP_PARAMS, SAT, STATIC, WEATHER, simulate

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "models"
EVAL_FRACS = [0.4, 0.6, 0.8, 1.0]
CAL_FRACS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
KEYS_N = ["weather", "sat", "smask", "omask", "static", "crop", "y", "region"]


def subset(d, idx):
    return {k: d[k][idx] for k in KEYS_N if k in d}


def split_by_region(d, seed=0):
    """Hold out whole grid cells: measures generalisation to *new places*, not new years of seen places."""
    rng = np.random.default_rng(seed)
    regs = np.unique(d["region"]); rng.shuffle(regs)
    n = len(regs)
    cuts = [int(.65 * n), int(.75 * n), int(.85 * n)]
    groups = np.split(regs, cuts)
    return [subset(d, np.where(np.isin(d["region"], g))[0]) for g in groups]  # train, val, cal, test


def augment(d, rng, p_trunc=0.75, p_nosat=0.2, p_cloud=0.08):
    """Training-time augmentation: random season cutoffs, dropped satellite modality, extra cloud gaps."""
    n = len(d["crop"])
    frac = np.where(rng.random(n) < p_trunc, rng.uniform(0.3, 1.0, n), 1.0)
    a = truncate(d, frac)
    sm = a["smask"] & (rng.random(a["smask"].shape) > p_cloud) & (rng.random((n, 1)) > p_nosat)
    a["smask"] = sm; a["sat"] = d["sat"] * sm[..., None]
    return a


# ----------------------------------------------------------------------------- metrics
def metrics(y, pred, lo=None, hi=None):
    e = pred - y
    out = dict(rmse=float(np.sqrt(np.mean(e ** 2))), mae=float(np.mean(np.abs(e))),
               r2=float(1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2)),
               mape=float(np.mean(np.abs(e) / np.maximum(y, 0.3)) * 100))
    if lo is not None:
        out["coverage80"] = float(np.mean((y >= lo) & (y <= hi)))
        out["width80"] = float(np.mean(hi - lo))
    return out


# ----------------------------------------------------------------------------- GBM
def fit_gbm(Xtr, ztr, Xva, zva, n_est=700):
    models = {}
    for q in (0.1, 0.5, 0.9):
        m = lgb.LGBMRegressor(objective="quantile", alpha=q, n_estimators=n_est, learning_rate=0.04, num_leaves=31,
                              min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
                              reg_lambda=1.0, verbose=-1, n_jobs=1)
        m.fit(Xtr, ztr, eval_set=[(Xva, zva)], callbacks=[lgb.early_stopping(50, verbose=False)])
        models[q] = m
    return models


def gbm_predict(models, X):
    p = np.stack([models[q].predict(X) for q in (0.1, 0.5, 0.9)], 1)
    return np.sort(p, 1)


# ----------------------------------------------------------------------------- deep model
def train_deep(tr, va, norm, epochs, seed=0, log=print):
    torch.manual_seed(seed); torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    model = CropFormer()
    ema = copy.deepcopy(model)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    n = len(tr["crop"]); bs = 128
    steps = epochs * ((n + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps, pct_start=0.15)
    va_aug = augment(va, np.random.default_rng(123))
    zva = torch.tensor(norm.z(va["y"], va["crop"]), dtype=torch.float32)
    best, best_state, bad = 1e9, None, 0
    for ep in range(epochs):
        t0 = time.time(); model.train()
        a = augment(tr, rng)
        T_ = norm.tensors(a)
        z = torch.tensor(norm.z(tr["y"], tr["crop"]), dtype=torch.float32)
        perm = torch.randperm(n); tot = 0.0
        for i in range(0, n, bs):
            ix = perm[i:i + bs]
            w = T_["w"][ix] + 0.03 * torch.randn_like(T_["w"][ix]) * T_["om"][ix][..., None]  # sensor noise
            pred = model(w, T_["s"][ix], T_["sm"][ix], T_["om"][ix], T_["st"][ix], T_["crop"][ix])
            loss = pinball(pred, z[ix])
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); tot += loss.item() * len(ix)
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(0.99).add_(pm, alpha=0.01)
        pv = forward_np(ema, norm, va_aug)
        vloss = pinball(torch.tensor(pv), zva).item()
        log(f"  epoch {ep + 1:2d}/{epochs}  train {tot / n:.4f}  val {vloss:.4f}  ({time.time() - t0:.0f}s)")
        if vloss < best - 1e-4:
            best, bad, best_state = vloss, 0, copy.deepcopy(ema.state_dict())
        else:
            bad += 1
            if bad >= 8:
                break
    ema.load_state_dict(best_state)
    return ema


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    t_start = time.time()

    if args.data:
        z = np.load(args.data); data = {k: z[k] for k in z.files}
    else:
        print(f"Simulating {args.n} field-seasons ..."); data = simulate(args.n, args.seed)
    tr, va, cal, te = split_by_region(data)
    print(f"split (region-disjoint): train {len(tr['y'])}  val {len(va['y'])}  cal {len(cal['y'])}  test {len(te['y'])}")
    norm = Norm.fit(tr)

    # ---- GBM on augmented copies (random cutoffs) ---------------------------------------
    rng = np.random.default_rng(1)
    def aug_copies(d, k):
        parts = [augment(d, rng) for _ in range(k)] + [d]
        return {key: np.concatenate([p[key] for p in parts]) for key in KEYS_N if key in d}
    trg, vag = aug_copies(tr, 3), aug_copies(va, 1)
    Xtr, names = gbm_features(trg); Xva, _ = gbm_features(vag)
    print(f"GBM features: {len(names)} | rows: {len(Xtr)}")
    t0 = time.time()
    gbm = fit_gbm(Xtr, norm.z(trg["y"], trg["crop"]), Xva, norm.z(vag["y"], vag["crop"]))
    print(f"GBM done in {time.time() - t0:.0f}s")
    for q, m in gbm.items():
        m.booster_.save_model(str(OUT / f"gbm_q{int(q * 100)}.txt"))

    # ---- deep model ----------------------------------------------------------------------
    print("Training CropFormer ...")
    t0 = time.time()
    deep = train_deep(tr, va, norm, args.epochs)
    print(f"CropFormer done in {time.time() - t0:.0f}s")
    torch.save(dict(state=deep.state_dict(), cfg=deep.cfg), OUT / "cropformer.pt")

    def predict_z(d):
        zd = forward_np(deep, norm, d)
        zg = gbm_predict(gbm, gbm_features(d)[0])
        return zd, zg

    # ---- blend weight on validation (mixed cutoffs) -----------------------------------------
    va_mix = truncate(va, np.random.default_rng(5).choice(CAL_FRACS, len(va["y"])))
    zd, zg = predict_z(va_mix); zy = norm.z(va_mix["y"], va_mix["crop"])
    ws = np.linspace(0, 1, 21)
    errs = [np.sqrt(np.mean((w * zd[:, 1] + (1 - w) * zg[:, 1] - zy) ** 2)) for w in ws]
    w_deep = float(ws[int(np.argmin(errs))])
    print(f"blend weight (deep) = {w_deep:.2f}")
    blend = lambda zd, zg: w_deep * zd + (1 - w_deep) * zg

    # ---- conformalised quantile regression, per season-progress --------------------------------
    alpha = 0.2; qhat = []
    for f in CAL_FRACS:
        c = truncate(cal, f)
        zd, zg = predict_z(c); zb = blend(zd, zg); zy = norm.z(c["y"], c["crop"])
        score = np.maximum(zb[:, 0] - zy, zy - zb[:, 2])
        k = int(np.ceil((len(score) + 1) * (1 - alpha))) - 1
        qhat.append(float(np.sort(score)[min(k, len(score) - 1)]))
    print("conformal q-hat by progress:", dict(zip(CAL_FRACS, np.round(qhat, 3))))

    # ---- test evaluation ---------------------------------------------------------------------
    report = dict(by_progress={}, by_crop={}, components={}, ablation={})
    for f in EVAL_FRACS:
        c = truncate(te, f); zd, zg = predict_z(c); zb = blend(zd, zg)
        qh = np.interp(f, CAL_FRACS, qhat)
        lo = norm.unz(zb[:, 0] - qh, c["crop"]); hi = norm.unz(zb[:, 2] + qh, c["crop"]); med = norm.unz(zb[:, 1], c["crop"])
        report["by_progress"][f"{int(f * 100)}%"] = metrics(c["y"], med, lo, hi)
        if f == 1.0:
            report["components"] = {
                "CropFormer (deep)": metrics(c["y"], norm.unz(zd[:, 1], c["crop"])),
                "LightGBM": metrics(c["y"], norm.unz(zg[:, 1], c["crop"])),
                "Ensemble": metrics(c["y"], med),
            }
            for ci, cn in enumerate(CROPS):
                m = c["crop"] == ci
                report["by_crop"][cn] = metrics(c["y"][m], med[m], lo[m], hi[m])
            # naive baselines for context
            report["components"]["Crop mean (naive)"] = metrics(c["y"], norm.y_mu[c["crop"]])
    print(json.dumps(report["by_progress"], indent=1))

    # ---- modality ablation (GBM, full season, median only, region-disjoint test) --------------
    Xte_full, _ = gbm_features(te)
    subs = feature_subsets(names)
    ztr = norm.z(trg["y"], trg["crop"]); zva_ = norm.z(vag["y"], vag["crop"])
    full_tr = np.concatenate([np.arange(len(tr["y"]) * 3, len(Xtr))])  # rows that are un-truncated originals
    for name, cols in subs.items():
        m = lgb.LGBMRegressor(objective="regression", n_estimators=400, learning_rate=0.06, num_leaves=31,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, n_jobs=1)
        m.fit(Xtr[full_tr][:, cols], ztr[full_tr], eval_set=[(Xva[:, cols][-len(va["y"]):], zva_[-len(va["y"]):])],
              callbacks=[lgb.early_stopping(40, verbose=False)])
        p = norm.unz(m.predict(Xte_full[:, cols]), te["crop"])
        report["ablation"][name] = metrics(te["y"], p)
    print({k: round(v["r2"], 3) for k, v in report["ablation"].items()})

    # ---- artefacts for serving -----------------------------------------------------------------
    clim = np.zeros((5, 24, 6), dtype=np.float32)       # per-crop weekly mean weather (explanation baseline)
    for c in range(5):
        m = tr["crop"] == c
        om = tr["omask"][m]
        clim[c] = (tr["weather"][m] * om[..., None]).sum(0) / np.maximum(om.sum(0), 1)[:, None]
    static_mean = np.stack([tr["static"][tr["crop"] == c].mean(0) for c in range(5)])
    meta = dict(
        norm=norm.to_dict(), w_deep=w_deep, cal_fracs=CAL_FRACS, qhat=qhat, gbm_features=names,
        clim=clim.tolist(), static_mean=static_mean.tolist(),
        static_range={n: [float(np.percentile(tr["static"][:, i], 1)), float(np.percentile(tr["static"][:, i], 99))] for i, n in enumerate(STATIC)},
        crops=CROPS, crop_params={c: {k: v for k, v in CROP_PARAMS[c].items() if k in ("L", "yp")} for c in CROPS},
        weather=WEATHER, sat=SAT, static=STATIC,
        yield_stats={c: dict(mean=float(tr["y"][tr["crop"] == i].mean()), p10=float(np.percentile(tr["y"][tr["crop"] == i], 10)),
                             p90=float(np.percentile(tr["y"][tr["crop"] == i], 90))) for i, c in enumerate(CROPS)},
    )
    (OUT / "meta.json").write_text(json.dumps(meta))
    report["info"] = dict(n_train=int(len(tr["y"])), n_test=int(len(te["y"])), data="simulated" if not args.data else Path(args.data).name,
                          split="region-disjoint (whole 2-degree cells held out)", conformal_target=1 - alpha,
                          blend_weight_deep=w_deep, train_minutes=round((time.time() - t_start) / 60, 1))
    (OUT / "metrics.json").write_text(json.dumps(report, indent=1))
    print(f"Saved artefacts to {OUT}  (total {(time.time() - t_start) / 60:.1f} min)")


if __name__ == "__main__":
    main()
