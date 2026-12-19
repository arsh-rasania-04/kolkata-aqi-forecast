# Kolkata AQI Forecaster
![CI](https://github.com/arsh-rasania-04/kolkata-aqi-forecast/actions/workflows/ci.yml/badge.svg)

24-hour AQI forecasting for Kolkata (Victoria Memorial station) with an LSTM ensemble,
served through a Streamlit dashboard.

**Live demo:** https://kolkata-aqi-forecast.streamlit.app

![dashboard](docs/dashboard.png)

## What it does

Given the previous 7 days of hourly AQI and weather, the model forecasts the next 24 hours of AQI.
The dashboard replays Sep-Dec 2025, a period the deployed models never saw in training, and
shows forecast vs persistence baseline vs actual for any time with a complete input window.

## Results

Test period: **Sep-Dec 2025**, evaluated once after all model choices were frozen. Metric: MAE (AQI points).

| Horizon | Persistence | Gradient boosting | LSTM ensemble |
|---|---|---|---|
| 1 h | 1.50 | 1.42 | 1.53 |
| 6 h | 7.03 | 6.97 | 6.95 |
| 12 h | 12.48 | 12.35 | 12.28 |
| 24 h | 22.13 | 22.44 | **21.14** |

Overall MAE across all 24 horizons: persistence 12.59, LSTM ensemble 12.26 (about 2.6% better).

**Honest reading:** CPCB AQI is a smoothed index, so "same as now" is a strong baseline. The LSTM
gives a small gain that only shows up at longer horizons (about 4.5% at 24 h) and is not a clear
win at 1 h. The test set is a single winter and I did not compute confidence intervals, so treat
the gain as suggestive, not proven. On individual windows the model often loses to persistence.

## Data

- **AQI:** CPCB hourly station-level AQI, Victoria Memorial, Jan 2022 - Dec 2025 (manual xlsx downloads, parsed in `src/ingest_aqi.py`)
- **Weather:** Open-Meteo historical archive (temperature, humidity, wind, pressure, rain)
- Missing AQI: about 5.5% of hours. Gaps up to 6 hours are interpolated; longer gaps stay NaN and any window touching them is dropped.

## Method

- Input: 168 h (7 days) x 10 features. Output: next 24 h of AQI.
- Model: 1-layer LSTM (32 units) predicting a correction on top of the last observed AQI, so it starts from persistence. Ensemble of 5 seeds.
- Time-based splits only. Scalers are fit on the training windows only. Windows whose targets overlap the next split are excluded.
- Protocol: tune the epoch count on a validation winter (Sep-Dec 2024), then refit on everything before Sep 2025 and evaluate once on the test period.
- Baselines: persistence and a gradient-boosting model (one per horizon, predicting the change from the last AQI).

## What went wrong along the way (and what I learned)

- **Distribution shift:** December mean AQI fell from 289 (2022) to 211 (2023) to 168 (2024). A first version with day-of-year features memorised high winter values and over-predicted Nov-Dec 2024 by about 16-18 AQI points. Removing the seasonal features fixed most of it.
- **Validation design:** validating on mostly low-AQI months picked a bad model. Validating on a winter ramp-up period fixed model selection.
- **Early stopping chose epoch 1-2:** the model overfits quickly with few independent windows, so the final models are trained for 1 epoch.

## Limitations

- Single station, single city
- Dashboard is a **replay**, not a live feed. CPCB data is downloaded manually, so there is no automatic ingestion yet
- One test winter, no confidence intervals or prediction intervals
- Forecast is a smooth trend; it does not capture sudden spikes

## Project structure
src/ ingest, features, windows, model, training, baselines, prediction
api/main.py FastAPI service (/forecast, /valid_times, /health, /meta)
app/ Streamlit dashboard
artifacts/ deployed model weights and scaler
deploy_data/ replay data used by the dashboard
Dockerfile      container for the API (written but not yet tested)


## Run locally

````bash
pip install -r requirements-dev.txt
streamlit run app/streamlit_app.py        # dashboard
uvicorn api.main:app --reload             # API
````

Retrain (needs the raw CPCB xlsx files in `data/raw/`):

````bash
python src/train.py --mode tune
python src/train.py --mode final --epochs 1
python src/baselines.py
````

## Possible next steps

- Live ingestion (e.g. OpenAQ) instead of replay
- More stations
- Future weather forecasts as model input
- Prediction intervals via quantile loss
- CI with tests and scheduled retraining