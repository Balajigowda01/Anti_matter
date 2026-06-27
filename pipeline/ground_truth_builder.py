import requests
from pathlib import Path
import pandas as pd
import numpy as np
from datetime import timedelta
import json
from scipy.optimize import curve_fit
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class GroundTruthBuilder:
    def __init__(self, data_dir: str):
        self.data_dir = Path(data_dir)
        self.models_dir = Path("models")
        self.models_dir.mkdir(parents=True, exist_ok=True)

    def download_goes_catalog(self, start_date=None, end_date=None, save_path=None):
        """
        Download GOES flare event list from NOAA SWPC.
        Primary: NOAA JSON API (last 7 days).
        """
        url = "https://services.swpc.noaa.gov/json/goes/primary/xray-flares-7-day.json"
        try:
            r = requests.get(url, timeout=30)
            r.raise_for_status()
            events = r.json()
            if save_path:
                with open(save_path, 'w') as f:
                    json.dump(events, f)
            return events
        except Exception as e:
            logger.error(f"Error downloading GOES catalog: {e}")
            return []

    def parse_noaa_event_list(self, filepath):
        """Parse NOAA NGDC fixed-width flare event files"""
        try:
            # Simple fallback for fixed-width text
            df = pd.read_fwf(filepath, skiprows=5)
            return df
        except Exception as e:
            logger.error(f"Error parsing NOAA event list {filepath}: {e}")
            return pd.DataFrame()

    def process_goes_events_to_df(self, events):
        """Convert JSON events to DataFrame and ensure datetime."""
        if not events:
            return pd.DataFrame(columns=['begin_time', 'peak_time', 'end_time', 'max_flux', 'goes_class'])
        
        df = pd.DataFrame(events)
        for col in ['time_tag', 'begin_time', 'peak_time', 'end_time']:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col])
        
        if 'max_flux' not in df.columns and 'peak_flux' in df.columns:
             df['max_flux'] = df['peak_flux']
             
        # Extract GOES class string if needed, NOAA JSON often gives 'max_flux' as float
        if 'goes_class' not in df.columns and 'max_flux' in df.columns:
            def flux_to_class(flux):
                if pd.isna(flux): return 'A'
                if flux >= 1e-4: return 'X'
                if flux >= 1e-5: return 'M'
                if flux >= 1e-6: return 'C'
                if flux >= 1e-7: return 'B'
                return 'A'
            df['goes_class'] = df['max_flux'].apply(flux_to_class)
            
        return df

    def assign_labels(self, feature_matrix: pd.DataFrame, goes_df: pd.DataFrame):
        """
        Assign labels to feature matrix bins based on GOES flares.
        nowcast_label: peak within [t-2min, t+2min]
        forecast_label_N: peak within (t, t+N]
        """
        logger.info("Assigning GOES labels to feature matrix...")
        fm = feature_matrix.copy()
        
        # Ensure time column is datetime
        if 'time_utc' not in fm.columns:
            logger.error("feature_matrix must have 'time_utc' column")
            return fm
            
        fm['time_utc'] = pd.to_datetime(fm['time_utc'])
        
        # Init label columns
        fm['nowcast_label'] = 0
        for n in [5, 10, 15, 30]:
            fm[f'forecast_label_{n}'] = 0
        fm['flare_class'] = 'A'
        fm['peak_flux_goes'] = np.nan
        
        if goes_df.empty:
            logger.warning("GOES catalog is empty. Returning 0 labels.")
            return fm

        # For each row in feature_matrix, check if a GOES flare matches criteria
        for idx, row in fm.iterrows():
            t = row['time_utc']
            
            # nowcast: [t-2m, t+2m]
            t_minus_2 = t - timedelta(minutes=2)
            t_plus_2 = t + timedelta(minutes=2)
            
            # find overlapping flares
            nowcast_flares = goes_df[(goes_df['peak_time'] >= t_minus_2) & (goes_df['peak_time'] <= t_plus_2)]
            if not nowcast_flares.empty:
                fm.at[idx, 'nowcast_label'] = 1
                best_flare = nowcast_flares.sort_values('max_flux', ascending=False).iloc[0]
                fm.at[idx, 'flare_class'] = best_flare['goes_class']
                fm.at[idx, 'peak_flux_goes'] = best_flare['max_flux']
            
            # forecast
            for n in [5, 10, 15, 30]:
                t_plus_n = t + timedelta(minutes=n)
                forecast_flares = goes_df[(goes_df['peak_time'] > t) & (goes_df['peak_time'] <= t_plus_n)]
                if not forecast_flares.empty:
                    fm.at[idx, f'forecast_label_{n}'] = 1
                    
        return fm

    def calibrate_solexs_to_goes(self, fm: pd.DataFrame):
        """
        Fit a power-law: GOES_flux = a * (SoLEXS_rate)^b
        using scipy.optimize.curve_fit
        """
        logger.info("Calibrating SoLEXS to GOES...")
        # Get rows where both solexs rate and GOES flux are valid and it's a flare peak
        calib_df = fm[(fm['nowcast_label'] == 1) & (fm['peak_flux_goes'].notna()) & (fm['soft_xray_rate'].notna())]
        
        if len(calib_df) < 5:
            logger.warning("Not enough events for robust cross-calibration. Needs at least 5. Skipping.")
            return None, None
            
        def power_law(x, a, b):
            return a * np.power(x, b)
            
        solexs_rates = calib_df['soft_xray_rate'].values
        goes_fluxes = calib_df['peak_flux_goes'].values
        
        try:
            popt, pcov = curve_fit(power_law, solexs_rates, goes_fluxes, 
                                   p0=[1e-6, 1.0], maxfev=5000)
            a, b = popt
            
            # Save coefficients
            calib_dict = {'a': float(a), 'b': float(b)}
            calib_path = self.models_dir / 'solexs_calibration.json'
            with open(calib_path, 'w') as f:
                json.dump(calib_dict, f)
            logger.info(f"Saved calibration coefficients to {calib_path}: a={a}, b={b}")
            return a, b
        except Exception as e:
            logger.error(f"Curve fit failed: {e}")
            return None, None

if __name__ == "__main__":
    builder = GroundTruthBuilder(data_dir="data")
    events = builder.download_goes_catalog(save_path="data/goes_recent.json")
    df = builder.process_goes_events_to_df(events)
    print(f"Downloaded {len(df)} GOES events.")
