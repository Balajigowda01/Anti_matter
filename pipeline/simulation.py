import pandas as pd
import numpy as np
import time
import os
import joblib
import torch
import logging
import os, sys; sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.config import MODELS_DIR, CATALOGS_DIR
from pipeline.forecasting import SolarFlareLSTM

logger = logging.getLogger(__name__)

def run_simulation(df_features, speed=10, alert_threshold=0.75):
    logger.info(f"Starting real-time simulation at {speed}x speed...")
    
    rf_path = os.path.join(MODELS_DIR, 'nowcast_rf.pkl')
    rf_thresh_path = os.path.join(MODELS_DIR, 'nowcast_rf_threshold.pkl')
    lstm_path = os.path.join(MODELS_DIR, 'forecaster_lstm.pth')
    
    rf_model = joblib.load(rf_path) if os.path.exists(rf_path) else None
    rf_threshold = joblib.load(rf_thresh_path) if os.path.exists(rf_thresh_path) else 0.5
    
    lstm_model = None
    feature_cols = [c for c in df_features.columns if c not in ['forecast_label_5', 'forecast_label_10', 'forecast_label_15', 'forecast_label_30', 'nowcast_label', 'flare_class', 'peak_flux']]
    
    if os.path.exists(lstm_path):
        lstm_model = SolarFlareLSTM(input_dim=len(feature_cols))
        lstm_model.load_state_dict(torch.load(lstm_path))
        lstm_model.eval()
        
    alerts = []
    seq_length = 60
    
    for t in range(seq_length, len(df_features)):
        start_time = time.time()
        
        current_time = df_features.index[t]
        current_features = df_features.iloc[t][feature_cols].values.reshape(1, -1)
        history_window = df_features.iloc[t-seq_length:t][feature_cols].values.reshape(1, seq_length, -1)
        
        nowcast_prob = 0.0
        if rf_model is not None:
            nowcast_prob = rf_model.predict_proba(current_features)[0][1]
            
        p10_prob = 0.0
        if lstm_model is not None:
            with torch.no_grad():
                lstm_preds = lstm_model(torch.tensor(history_window, dtype=torch.float32)).numpy()[0]
                p10_prob = lstm_preds[1]
                
        if nowcast_prob > rf_threshold or p10_prob > alert_threshold:
            alert = {
                'timestamp': current_time,
                'nowcast_prob': nowcast_prob,
                'forecast_p10': p10_prob,
                'lead_time_est': 10 if p10_prob > alert_threshold else 0
            }
            alerts.append(alert)
            logger.warning(f"ALERT Triggered at {current_time}! Nowcast: {nowcast_prob:.2f}, Forecast P10: {p10_prob:.2f}")
            
        elapsed = time.time() - start_time
        target_delay = 1.0 / speed 
        delay = target_delay - elapsed
        if delay > 0:
            time.sleep(delay)
            
    alerts_df = pd.DataFrame(alerts)
    out_path = os.path.join(CATALOGS_DIR, "simulation_log.csv")
    alerts_df.to_csv(out_path, index=False)
    logger.info(f"Simulation completed. {len(alerts)} alerts logged to {out_path}")
