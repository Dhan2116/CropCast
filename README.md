# CropCast: multimodal crop-yield forecasting

Forecasts field-level yield (t/ha) for rice, wheat, maize, cotton and soybean from **weekly weather + soil tests +
management + cloud-gapped satellite indices (NDVI/EVI/NDWI)**, with a calibrated 80% range, an explanation of
what is driving the forecast, and a fertiliser/irrigation optimiser.

## Run it
```bash
pip install -r requirements.txt            # installs the API and ML libraries
uvicorn backend.app.main:app --port 8000   # starts the API (trained models are already in ./models)
cd frontend && npm install && npm run dev  # starts the UI on :5173 (proxies /api to :8000)
pytest -q                                  # 16 tests: API, calibration, early-season behaviour, optimiser
docker compose up --build                  # alternative: one container on :8000 (API + built UI)
```
Retrain (about 4 minutes on one CPU core): `python -m ml.train --n 12000 --epochs 28`

## Architecture
| Layer | What it does |
|---|---|
| `ml/simulate.py` | Process-based simulator (water balance, heat/cold stress, N/P/K/pH limits, canopy, satellite with clouds) that produces training data with known ground truth |
| `ml/model.py` | **CropFormer**: Transformer over weekly weather+satellite tokens; learned "missing image" token; soil+management+crop condition the weather tokens (FiLM); 3 quantile heads |
| `ml/features.py` + `ml/train.py` | LightGBM quantile branch on agronomic features (GDD, heat days at flowering, water balance, NDVI integral...), blend, **conformalised** intervals per season progress |
| `ml/predictor.py` | Inference, early-season forecast path, counterfactual driver attribution, margin optimiser |
| `backend/app` | FastAPI: `/api/predict /forecast-path /explain /optimize /demo /model /live/weather /live/soil` |
| `frontend` | React + Recharts UI |

Training choices that matter: random season cutoffs (so it forecasts mid-season), whole-satellite-modality dropout and
extra cloud gaps (so it works without imagery), region-disjoint splits (tests generalisation to new places).

## Results (simulated data, held-out regions, 1,778 test field-seasons)
| Season elapsed | R² | MAE (t/ha) | 80% range hit rate |
|---|---|---|---|
| 40% | 0.83 | 0.53 | 79% |
| 60% | 0.91 | 0.38 | 79% |
| 80% | 0.95 | 0.28 | 79% |
| 100% | 0.96 | 0.25 | 82% |

Full season R²: ensemble 0.959, CropFormer 0.958, LightGBM 0.941, crop-mean baseline 0.511.
Modality ablation (LightGBM): weather only 0.912, soil+management only 0.713, satellite only 0.768,
weather+soil+management 0.938, all 0.945.

**These numbers describe the simulator, not real farms.** The pipeline is verified; field accuracy is not.

## Using real data
Save an `.npz` with the keys `simulate()` returns: `weather [N,24,6]` (tmax, tmin, rain, solar, rh, et0), `sat [N,24,3]`,
`smask`, `omask` (bool [N,24]), `static [N,11]` (order in `ml/simulate.py: STATIC`), `crop` (0-4), `y` (t/ha), `region` (group id).
Then `python -m ml.train --data yours.npz`. Sources: ERA5/Open-Meteo, SoilGrids + soil-test labs, Sentinel-2/MODIS, district yield statistics.

## Known limits
- Live connectors (Open-Meteo, SoilGrids) are written but were not exercised against the real services; P and K default to regional medians.
- No satellite provider is wired in; paste NDVI in the UI or extend `data_sources.py`.
- Management "what-ifs" and driver bars are model-based, not causal evidence from trials.
- Crops and 2-degree India-like climate range are those in `simulate.py`; extend before using elsewhere.
