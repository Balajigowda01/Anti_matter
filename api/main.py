from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional, List
import numpy as np
import pandas as pd
import json
from pathlib import Path
from datetime import datetime
import sys
import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)

from pipeline.model_cache import ModelCache

app = FastAPI(
    title="Aditya-L1 Solar Flare Prediction API",
    description=(
        "Real-time solar flare nowcasting and forecasting "
        "using SoLEXS, HEL1OS, SUIT, and VELC instrument data "
        "from ISRO's Aditya-L1 mission."
    ),
    version="1.0.0",
    docs_url="/docs",       # Swagger UI at /docs
    redoc_url="/redoc"      # ReDoc at /redoc
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

cache = ModelCache()

@app.on_event("startup")
async def startup_event():
    cache.load_all()
    print("✅ Models pre-loaded and API ready")

class FlareInput(BaseModel):
    timestamp_utc: str = Field(..., example="2024-05-10T14:30:00", description="ISO 8601 UTC timestamp")
    soft_xray_rate: float = Field(..., gt=0, example=1.2e-6, description="SoLEXS soft X-ray count rate")
    hard_xray_rate: float = Field(..., gt=0, example=3.4e-7, description="HEL1OS hard X-ray count rate")
    soft_xray_slope: float = Field(..., example=2.1e-8, description="30-min rolling slope")
    hard_xray_slope: float = Field(..., example=8.3e-9, description="30-min rolling slope")
    spectral_hardness_ratio: float = Field(..., example=0.28, description="hard/soft")
    hr_ratio_accel: float = Field(default=0.0, example=0.003, description="2nd derivative of HR")
    neupert_deviation: float = Field(default=0.0, example=-0.12, description="Deviation from Neupert integral")
    wavelet_impulsive_ratio: float = Field(default=0.0, example=1.45, description="Fine/coarse wavelet ratio")
    suit_uv_flux: Optional[float] = Field(default=None, example=4.2e4, description="SUIT UV total flux")
    velc_limb_brightness: Optional[float] = Field(default=None, example=8.7e3, description="VELC brightness")

class NowcastResponse(BaseModel):
    timestamp_utc: str
    nowcast_probability: float
    alert_status: str
    predicted_class: str
    confidence: float
    instruments_used: List[str]

class ForecastResponse(BaseModel):
    timestamp_utc: str
    probability_5min: float
    probability_10min: float
    probability_15min: float
    probability_30min: float
    recommended_lead_time_minutes: int
    alert_status: str

class ExplainResponse(BaseModel):
    timestamp_utc: str
    top_features: List[dict]
    base_probability: float
    final_probability: float
    narrative: str

@app.get("/health", tags=["System"])
async def health_check():
    return {
        "status": "operational",
        "models_loaded": getattr(cache, '_loaded', False),
        "timestamp_utc": datetime.utcnow().isoformat(),
        "version": "1.0.0"
    }

@app.get("/catalog/recent", tags=["Catalog"])
async def get_recent_events(limit: int = 20):
    catalog_path = Path("catalogs/master_flare_catalog.csv")
    if not catalog_path.exists():
        raise HTTPException(status_code=404, detail="No catalog found. Run pipeline first.")
    df = pd.read_csv(catalog_path)
    if 'peak_time' in df.columns:
        df = df.sort_values('peak_time', ascending=False).head(limit)
    return {
        "count": len(df),
        "events": df.to_dict(orient='records')
    }

@app.post("/nowcast", response_model=NowcastResponse, tags=["Prediction"])
async def nowcast_flare(data: FlareInput):
    feature_vector = _build_feature_vector(data)
    
    instruments = ['SoLEXS', 'HEL1OS']
    if data.suit_uv_flux is not None:
        instruments.append('SUIT')
    if data.velc_limb_brightness is not None:
        instruments.append('VELC')
        
    thresholds = getattr(cache, 'thresholds', {})
    threshold = thresholds.get('ensemble', 0.5)
    
    prob = cache.predict_ensemble(feature_vector)
    
    if prob > threshold:
        alert_status = "CONFIRMED_ALERT"
    elif prob > threshold * 0.75:
        alert_status = "TENTATIVE_ALERT"
    else:
        alert_status = "NO_ALERT"
        
    class_probs = _predict_flare_class(feature_vector)
    predicted_class = max(class_probs, key=class_probs.get) if alert_status != "NO_ALERT" else "NONE"
    
    rf_prob = 0.0
    xgb_prob = 0.0
    if hasattr(cache, 'rf_nowcaster') and cache.rf_nowcaster:
        rf_prob = cache.rf_nowcaster.predict_proba(feature_vector.reshape(1, -1))[0, 1]
    if hasattr(cache, 'xgb_nowcaster') and cache.xgb_nowcaster:
        xgb_prob = cache.xgb_nowcaster.predict_proba(feature_vector.reshape(1, -1))[0, 1]
        
    confidence = 1.0 - abs(rf_prob - xgb_prob)
    
    return NowcastResponse(
        timestamp_utc=data.timestamp_utc,
        nowcast_probability=round(float(prob), 4),
        alert_status=alert_status,
        predicted_class=predicted_class,
        confidence=round(float(confidence), 4),
        instruments_used=instruments
    )

@app.post("/forecast", response_model=ForecastResponse, tags=["Prediction"])
async def forecast_flare(data: FlareInput):
    feature_vector = _build_feature_vector(data)
    sequence = np.zeros((60, len(feature_vector)))
    sequence[-1] = feature_vector
    
    p5, p10, p15, p30 = 0.0, 0.0, 0.0, 0.0
    
    if hasattr(cache, 'lstm_forecaster') and cache.lstm_forecaster:
        import torch
        x = torch.FloatTensor(sequence).unsqueeze(0)
        with torch.no_grad():
            probs = cache.lstm_forecaster(x).squeeze().numpy()
        p5, p10, p15, p30 = float(probs[0]), float(probs[1]), float(probs[2]), float(probs[3])
    else:
        # Dummy values if LSTM not loaded
        p5, p10, p15, p30 = 0.1, 0.15, 0.2, 0.25
        
    thresh = getattr(cache, 'thresholds', {}).get('lstm_p10', 0.5)
    if p5 > thresh: lead = 5
    elif p10 > thresh: lead = 10
    elif p15 > thresh: lead = 15
    elif p30 > thresh: lead = 30
    else: lead = 0
    
    alert_status = "FORECAST_ALERT" if lead > 0 else "NO_ALERT"
    
    return ForecastResponse(
        timestamp_utc=data.timestamp_utc,
        probability_5min=round(p5, 4),
        probability_10min=round(p10, 4),
        probability_15min=round(p15, 4),
        probability_30min=round(p30, 4),
        recommended_lead_time_minutes=lead,
        alert_status=alert_status
    )

@app.post("/explain", response_model=ExplainResponse, tags=["Explainability"])
async def explain_prediction(data: FlareInput):
    feature_vector = _build_feature_vector(data)
    feature_names = _get_feature_names()
    
    if hasattr(cache, 'shap_explainer') and cache.shap_explainer:
        sv = cache.shap_explainer.shap_values(feature_vector.reshape(1, -1))
        sv_vals = sv[1][0] if isinstance(sv, list) else sv[0]
        base_val = float(cache.shap_explainer.expected_value[1] if isinstance(cache.shap_explainer.expected_value, list) else cache.shap_explainer.expected_value)
    else:
        # Dummy if no explainer loaded
        sv_vals = np.random.uniform(-0.1, 0.1, len(feature_vector))
        base_val = 0.1
        
    pairs = sorted(zip(feature_names, sv_vals), key=lambda x: abs(x[1]), reverse=True)[:10]
    
    top_features = [
        {
            "feature": name,
            "shap_value": round(float(val), 5),
            "direction": "increases_flare_prob" if val > 0 else "decreases_flare_prob",
            "magnitude": "HIGH" if abs(val) > 0.1 else "MEDIUM" if abs(val) > 0.05 else "LOW"
        }
        for name, val in pairs
    ]
    
    top_positive = [f["feature"] for f in top_features if f["shap_value"] > 0][:3]
    narrative = _generate_narrative(top_positive, data)
    
    final_prob = cache.predict_ensemble(feature_vector)
    
    return ExplainResponse(
        timestamp_utc=data.timestamp_utc,
        top_features=top_features,
        base_probability=round(base_val, 4),
        final_probability=round(float(final_prob), 4),
        narrative=narrative
    )

def _generate_narrative(top_features, data):
    phrases = {
        'hr_ratio_accel': "hard X-ray spectral acceleration",
        'neupert_deviation': "deviation from the Neupert integral relation",
        'wavelet_impulsive_ratio': "impulsive sub-minute energy burst",
        'soft_xray_slope': "rapidly rising soft X-ray emission",
        'hard_xray_slope': "simultaneously rising hard X-ray emission",
        'suit_brightening_rate': "UV chromospheric brightening in SUIT",
        'spectral_hardness_ratio': "hardening X-ray spectrum"
    }
    drivers = [phrases.get(f, f) for f in top_features[:3]]
    if drivers:
        return f"Alert triggered primarily by: {', '.join(drivers)}. These patterns are consistent with magnetic energy release in the solar corona preceding a flare event."
    return "No significant positive drivers detected."

@app.get("/status/instruments", tags=["System"])
async def instrument_status():
    health_path = Path("logs/instrument_health.json")
    if not health_path.exists():
        return {"status": "health_log_not_found", "instruments": {}}
    with open(health_path) as f:
        health = json.load(f)
    return {"status": "ok", "instruments": health, "queried_at_utc": datetime.utcnow().isoformat()}

def _build_feature_vector(data: FlareInput) -> np.ndarray:
    feature_names = _get_feature_names()
    vec = np.zeros(len(feature_names))
    
    mapping = {
        'soft_xray_rate': data.soft_xray_rate,
        'hard_xray_rate': data.hard_xray_rate,
        'soft_xray_slope': data.soft_xray_slope,
        'hard_xray_slope': data.hard_xray_slope,
        'spectral_hardness_ratio': data.spectral_hardness_ratio,
        'hr_ratio_accel': data.hr_ratio_accel,
        'neupert_deviation': data.neupert_deviation,
        'wavelet_impulsive_ratio': data.wavelet_impulsive_ratio,
        'suit_uv_flux': data.suit_uv_flux or 0.0,
        'velc_limb_brightness': data.velc_limb_brightness or 0.0,
    }
    
    for i, name in enumerate(feature_names):
        if name in mapping:
            vec[i] = mapping[name]
    return vec

def _get_feature_names():
    import joblib
    path = Path('models/rf_feature_names.pkl')
    if path.exists():
        return joblib.load(path)
    return [f'feature_{i}' for i in range(50)]

def _predict_flare_class(feature_vector):
    class_model_path = Path('models/flare_class_rf.pkl')
    if class_model_path.exists():
        import joblib
        clf = joblib.load(class_model_path)
        probs = clf.predict_proba(feature_vector.reshape(1, -1))[0]
        return dict(zip(clf.classes_, probs))
    return {'NONE': 1.0}
