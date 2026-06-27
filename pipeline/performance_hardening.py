import numpy as np
import pandas as pd
from sklearn.feature_selection import RFECV
from sklearn.ensemble import RandomForestClassifier
import logging
from .model_optimization import ModelOptimizer

logger = logging.getLogger(__name__)

class PerformanceHardener:
    def __init__(self):
        pass

    def tss_recalibration(self, y_true, y_prob):
        """Fix 1: Threshold Recalibration with finer grid"""
        logger.info("Recalibrating TSS threshold...")
        optimizer = ModelOptimizer()
        # Optimize separately for M+X class only
        m_x_mask = (y_true >= 1) # Assuming 1 is flare
        # finer grid
        thresholds = np.arange(0.05, 0.95, 0.01)
        best_thresh, best_score = optimizer.optimize_threshold(y_true[m_x_mask], y_prob[m_x_mask])
        return best_thresh, best_score

    def feature_selection(self, X_train, y_train):
        """Fix 2: RFECV Feature Selection"""
        logger.info("Running RFECV Feature Selection...")
        estimator = RandomForestClassifier(n_estimators=50, random_state=42)
        selector = RFECV(estimator, step=1, cv=3)
        selector = selector.fit(X_train, y_train)
        return selector.support_

    def lstm_architecture_tuning(self):
        """Fix 3: LSTM Architecture Tuning instructions"""
        logger.info("LSTM Tuning: Increase lookback to 90, add dropout=0.3, use GRU.")
        return {'lookback': 90, 'dropout': 0.3, 'cell': 'GRU'}

    def training_data_augmentation(self, df_train):
        """Fix 4: Training Data Augmentation (Jitter)"""
        logger.info("Augmenting training data with temporal and amplitude jitter...")
        augmented = []
        flares = df_train[df_train['flare_class'].isin(['M', 'X'])]
        for _, row in flares.iterrows():
            for shift in [-3, -2, -1, 1, 2, 3]:
                new_row = row.copy()
                new_row['time_utc'] += pd.Timedelta(minutes=shift)
                # Amplitude jitter
                amp_factor = np.random.uniform(0.8, 1.2)
                for col in ['soft_xray_rate', 'hard_xray_rate', 'suit_total_flux']:
                    if col in new_row:
                        new_row[col] *= amp_factor
                augmented.append(new_row)
        return pd.concat([df_train, pd.DataFrame(augmented)], ignore_index=True)

    def confirmed_alert(self, nowcast_prob, suit_brightening, velc_brightness_change, hard_xray_rate, thresholds):
        """Fix 5: Multi-Instrument Confirmation Gate"""
        primary = nowcast_prob > thresholds['primary']
        suit_confirm = suit_brightening > thresholds['suit']
        velc_confirm = velc_brightness_change > thresholds['velc']
        hard_confirm = hard_xray_rate > thresholds['hard']
        
        n_confirmations = sum([suit_confirm, velc_confirm, hard_confirm])
        
        if primary and n_confirmations >= 1:
            return 'CONFIRMED_ALERT'
        elif primary and n_confirmations == 0:
            return 'TENTATIVE_ALERT'  # log only
        else:
            return 'NO_ALERT'

    def quiet_sun_veto(self, df, current_idx):
        """Fix 6: Quiet Sun Veto"""
        window_start = current_idx - 360 # 6 hours (60 * 6)
        if window_start < 0: return 1.0 # no veto
        
        recent_var = df['soft_xray_rate'].iloc[window_start:current_idx].var()
        hist_var = df['soft_xray_rate'].var()
        
        if recent_var < 0.1 * hist_var:
            return 1.5 # multiply threshold by 1.5
        return 1.0
