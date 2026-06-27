import numpy as np
import json
from pathlib import Path
import logging
from sklearn.ensemble import RandomForestClassifier
import joblib

logger = logging.getLogger(__name__)

class ModelOptimizer:
    def __init__(self, models_dir="models"):
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        
    def optimize_threshold(self, y_true, y_prob, metric='TSS'):
        """
        Optimize probability threshold for rare event detection.
        """
        thresholds = np.arange(0.05, 0.95, 0.01)
        best_thresh, best_score = 0.5, -1
        
        for t in thresholds:
            y_pred = (y_prob >= t).astype(int)
            tp = ((y_pred==1) & (y_true==1)).sum()
            fp = ((y_pred==1) & (y_true==0)).sum()
            fn = ((y_pred==0) & (y_true==1)).sum()
            tn = ((y_pred==0) & (y_true==0)).sum()
            
            tpr = tp / (tp + fn + 1e-10)
            far = fp / (fp + tn + 1e-10)
            tss = tpr - far  # True Skill Statistic
            
            if metric == 'TSS' and tss > best_score:
                best_score = tss
                best_thresh = t
                
        return best_thresh, best_score
        
    def save_optimal_thresholds(self, thresholds_dict):
        """Save thresholds for various models."""
        path = self.models_dir / "optimal_thresholds.json"
        with open(path, 'w') as f:
            json.dump(thresholds_dict, f)
        logger.info(f"Saved optimal thresholds to {path}")
        
    def ensemble_predict(self, rf_prob, xgb_prob, lstm_prob, weights=None):
        """
        Combine model outputs. Weights set by validation TSS score.
        Higher TSS model gets more weight.
        """
        if weights is None:
            weights = [1/3, 1/3, 1/3]
            
        ensemble_prob = (weights[0] * rf_prob + 
                         weights[1] * xgb_prob + 
                         weights[2] * lstm_prob)
        return ensemble_prob
        
    def train_multiclass_flare_classifier(self, X_train, y_train_class):
        """
        Train multi-class RF for flare class probability (A, B, C, M, X).
        """
        logger.info("Training multi-class flare classifier...")
        rf = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
        rf.fit(X_train, y_train_class)
        
        path = self.models_dir / "flare_class_rf.pkl"
        joblib.dump(rf, path)
        logger.info(f"Saved flare class classifier to {path}")
        return rf
