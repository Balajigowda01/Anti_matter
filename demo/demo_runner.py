import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class DemoRunner:
    def __init__(self):
        self.demo_dir = Path("demo/demo_events")
        self.demo_dir.mkdir(parents=True, exist_ok=True)
        
    def prepare_demo_events(self, feature_matrix_path: str):
        """
        Extract curated 3-hour windows around X, M, C class flares,
        or generate synthetic ones if none exist.
        """
        logger.info("Preparing demo events...")
        path = Path(feature_matrix_path)
        if not path.exists():
            logger.error(f"Feature matrix not found at {path}")
            return
            
        fm = pd.read_parquet(path) if path.suffix == '.parquet' else pd.read_csv(path)
        fm['time_utc'] = pd.to_datetime(fm['time_utc'])
        
        # Look for X, M, C class
        for f_class in ['X', 'M', 'C']:
            class_flares = fm[fm['flare_class'] == f_class]
            
            if not class_flares.empty:
                # Pick the strongest one
                peak_event = class_flares.sort_values('peak_flux_goes', ascending=False).iloc[0]
                peak_time = peak_event['time_utc']
                
                # 3 hour window
                start_time = peak_time - pd.Timedelta(minutes=90)
                end_time = peak_time + pd.Timedelta(minutes=90)
                
                window_df = fm[(fm['time_utc'] >= start_time) & (fm['time_utc'] <= end_time)]
                out_path = self.demo_dir / f"event_{f_class}_class.parquet"
                window_df.to_parquet(out_path)
                logger.info(f"Saved {f_class}-class demo event to {out_path}")
            else:
                logger.warning(f"No {f_class}-class flares found in data. Generating synthetic...")
                self._generate_synthetic_event(f_class, fm)
                

    def _create_pure_synthetic(self, flare_class='X'):
        n_steps = 180
        t_array = np.linspace(-5400, 5400, n_steps)  # 3 hours, 180 min
        t_peak = 0
        
        t_peak_soft = 0
        t_peak_hard = -600  # 10 mins before soft

        # Soft X-ray
        log_noise = np.random.randn(n_steps) * 0.15
        soft = 1e-6 * np.exp(log_noise)
        soft = np.clip(soft, 1e-6 * 0.1, None)
        
        # Hard X-ray
        hard = 3e-7 * np.exp(np.random.randn(n_steps) * 0.20)
        hard = np.clip(hard, 3e-7 * 0.1, None)
        
        peak_mult = {'X': 10000, 'M': 1000, 'C': 100}.get(flare_class[0], 100)
        hard_mult = {'X': 5000, 'M': 500, 'C': 50}.get(flare_class[0], 50)
        
        for i, t in enumerate(t_array):
            dt_soft = t - t_peak_soft
            if dt_soft < 0:
                ff_soft = peak_mult * np.exp(-(dt_soft/120)**2)
            else:
                ff_soft = peak_mult * np.exp(-dt_soft/600)
            soft[i] *= max(1.0, ff_soft)
            
            dt_hard = t - t_peak_hard
            if dt_hard < 0:
                ff_hard = hard_mult * np.exp(-(dt_hard/90)**2)
            else:
                ff_hard = hard_mult * np.exp(-dt_hard/300)
            hard[i] *= max(1.0, ff_hard)
            
        def sigmoid(x):
            return 1 / (1 + np.exp(-x))
            
        # Probs with decay
        pre = t_array <= t_peak
        post = t_array > t_peak
        
        forecast_prob = np.zeros(n_steps)
        forecast_prob[pre] = sigmoid((t_array[pre] - (t_peak - 600)) / 120)
        forecast_prob[post] = np.exp(-(t_array[post] - t_peak) / 900) * 0.95 + 0.05
        
        nowcast_prob = np.zeros(n_steps)
        nowcast_prob[pre] = sigmoid((t_array[pre] - t_peak) / 60)
        nowcast_prob[post] = np.exp(-(t_array[post] - t_peak) / 600) * 0.95 + 0.05
        
        # Precursors
        hr_accel = np.zeros(n_steps)
        precursor_window = (t_array >= t_peak - 900) & (t_array <= t_peak + 120)
        hr_accel[precursor_window] = np.exp(-((t_array[precursor_window] - (t_peak - 300))/180)**2)
        hr_accel += np.abs(np.random.randn(n_steps)) * 0.02
        hr_accel = np.clip(hr_accel, 0, 1)
        
        wavelet = sigmoid((t_array - (t_peak - 600)) / 180)
        wavelet *= np.exp(-np.clip(t_array - t_peak, 0, None) / 480)
        wavelet += np.abs(np.random.randn(n_steps)) * 0.03
        wavelet = np.clip(wavelet, 0, 1)
        
        df = pd.DataFrame({
            'time_utc': pd.date_range('2024-01-01', periods=n_steps, freq='1min'),
            'soft_xray_rate': soft * 1e11,
            'hard_xray_rate': hard * 1e11,
            'p10': forecast_prob,
            'nowcast_prob': nowcast_prob,
            'hr_ratio_accel': hr_accel,
            'wavelet_impulsive_ratio': wavelet,
            'flare_class': f"{flare_class} (SYNTHETIC)"
        })
        return df

def generate_demo_instrument_health():
    import json
    from datetime import datetime
    import os
    
    health = {
        'solexs': {'status': 'online', 'color': 'green', 'last_valid_utc': datetime.utcnow().isoformat(), 'gti_coverage_pct': 94.2, 'data_rate_per_min': 60, 'snr': 45.3},
        'hel1os': {'status': 'online', 'color': 'green', 'last_valid_utc': datetime.utcnow().isoformat(), 'gti_coverage_pct': 91.7, 'data_rate_per_min': 60, 'snr': 38.1},
        'suit': {'status': 'online', 'color': 'green', 'last_valid_utc': datetime.utcnow().isoformat(), 'gti_coverage_pct': 88.5, 'data_rate_per_min': 1, 'snr': 52.4},
        'velc': {'status': 'online', 'color': 'green', 'last_valid_utc': datetime.utcnow().isoformat(), 'gti_coverage_pct': 85.3, 'data_rate_per_min': 1, 'snr': 29.8}
    }
    os.makedirs('logs', exist_ok=True)
    with open('logs/instrument_health.json', 'w') as f:
        json.dump(health, f, indent=2)
    return health

    def _generate_synthetic_event(self, flare_class: str, fm: pd.DataFrame):
        df = self._create_pure_synthetic(flare_class)
        out_path = self.demo_dir / f"event_{flare_class}_class.parquet"
        df.to_parquet(out_path)
        logger.info(f"Saved synthetic {flare_class}-class demo event to {out_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--feature-matrix", type=str, default="data/processed/feature_matrix.csv")
    args = parser.parse_args()
    
    runner = DemoRunner()
    if args.prepare:
        runner.prepare_demo_events(args.feature_matrix)
