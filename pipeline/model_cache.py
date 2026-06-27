"""
Pre-load all models at startup so demo has zero loading lag.
Call this once when starting dashboard or demo runner.
"""
import joblib
import json
from pathlib import Path
import os

class ModelCache:
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._loaded = False
        return cls._instance
    
    def load_all(self, models_dir='models/'):
        if self._loaded:
            return
        
        models = Path(models_dir)
        print("🔄 Pre-loading models into memory...")
        
        if not models.exists():
            print(f"Warning: Models directory {models_dir} does not exist.")
            self._loaded = True
            return
            
        try:
            if (models / 'nowcast_rf.pkl').exists():
                self.rf_nowcaster = joblib.load(models / 'nowcast_rf.pkl')
                
                # Pre-load SHAP explainer
                import shap
                self.shap_explainer = shap.TreeExplainer(self.rf_nowcaster)
            else:
                self.rf_nowcaster = None
                self.shap_explainer = None
                
            if (models / 'nowcast_xgb.pkl').exists():
                self.xgb_nowcaster = joblib.load(models / 'nowcast_xgb.pkl')
            else:
                self.xgb_nowcaster = None
                
            if (models / 'forecaster_lstm_best.pt').exists():
                import torch
                self.lstm_forecaster = torch.load(models / 'forecaster_lstm_best.pt', map_location='cpu')
                self.lstm_forecaster.eval()
            else:
                self.lstm_forecaster = None
                
            if (models / 'optimal_thresholds.json').exists():
                self.thresholds = json.load(open(models / 'optimal_thresholds.json'))
            else:
                self.thresholds = {}
                
            if (models / 'solexs_calibration.json').exists():
                self.calibration = json.load(open(models / 'solexs_calibration.json'))
            else:
                self.calibration = {}
                
            self._loaded = True
            print("✅ All models loaded and cached")
        except Exception as e:
            print(f"Error loading models: {e}")
            self._loaded = True
    
    def predict_ensemble(self, feature_vector):
        if not self.rf_nowcaster or not self.xgb_nowcaster:
            return 0.0
            
        rf_prob = self.rf_nowcaster.predict_proba(feature_vector.reshape(1, -1))[0, 1]
        xgb_prob = self.xgb_nowcaster.predict_proba(feature_vector.reshape(1, -1))[0, 1]
        return (rf_prob + xgb_prob) / 2
