import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))

from fastapi import FastAPI, HTTPException
from predict import Forecaster, MIN_AS_OF

app = FastAPI(title="Kolkata AQI Forecaster")
fc = Forecaster()  # loads models and replay data once at startup


@app.get("/health")
def health():
    return {"status": "ok", "models": len(fc.models)}


@app.get("/valid_times")
def valid_times():
    return {
        "count": len(fc.valid),
        "latest": fc.default_as_of.isoformat(),
        "as_of": [t.isoformat() for t in fc.valid],
    }


@app.get("/meta")
def meta():
    return {
        "station": "Victoria Memorial, Kolkata",
        "min_as_of": MIN_AS_OF.isoformat(),
        "max_as_of": fc.max_as_of.isoformat(),
        "latest_valid_as_of": fc.default_as_of.isoformat(),
        "note": "Replay of Sep-Dec 2025, which the models never saw in training.",
    }


@app.get("/forecast")
def forecast(as_of: str | None = None):
    try:
        return fc.forecast(as_of)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))