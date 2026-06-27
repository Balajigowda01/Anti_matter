import pandas as pd
import numpy as np
import logging
import pywt
from scipy.optimize import curve_fit

logger = logging.getLogger(__name__)

def extract_wavelet_energy(signal, wavelet='db4', levels=4):
    """
    Decompose signal into wavelet levels.
    Energy at fine scales (levels 1-2) captures impulsive flare rise.
    Energy at coarse scales (levels 3-4) captures slow background variation.
    Ratio of fine/coarse energy is a flare onset indicator.
    """
    if len(signal) < 2**levels:
        return 0.0
    
    try:
        coeffs = pywt.wavedec(signal, wavelet, level=levels)
        energies = [np.sum(c**2) for c in coeffs]
        fine_energy = sum(energies[:2])
        coarse_energy = sum(energies[2:]) + 1e-10
        return fine_energy / coarse_energy
    except Exception:
        return 0.0

def fit_spectral_index(energy_bands):
    """Fit power law index to instantaneous spectrum: N(E) ~ E^(-gamma)"""
    # Placeholder simplified spectral hardening rate
    # If we have low, mid, high bands, we fit gamma.
    # We will approximate based on hard vs soft ratio
    hard = energy_bands.get('hard', 0)
    soft = energy_bands.get('soft', 0)
    if soft <= 0: return 0.0
    # ratio = hard / soft, higher ratio -> harder spectrum (lower gamma)
    gamma = -np.log(hard / soft + 1e-10)
    return gamma

def compute_rolling_stats(df, col_name, windows=['5min', '15min']):
    for w in windows:
        w_name = w.replace('min', 'm')
        rolling = df[col_name].rolling(w)
        df[f'{col_name}_{w_name}_mean'] = rolling.mean()
        df[f'{col_name}_{w_name}_std'] = rolling.std()
    return df

def create_features(df_merged):
    logger.info("Computing advanced physics-informed features...")
    df = df_merged.copy()
    
    if df.empty:
        return df
        
    required_cols = ['soft_xray_rate', 'hard_xray_rate', 'suit_total_flux', 'velc_limb_brightness']
    for c in required_cols:
        if c not in df.columns:
            df[c] = 0.0
            
    df = df.sort_index() if isinstance(df.index, pd.DatetimeIndex) else df.sort_values('time_utc').set_index('time_utc')
            
    # Assuming 1-minute bins for gradient
    time_seconds = np.arange(len(df)) * 60.0
    soft_xray_rate = df['soft_xray_rate'].values
    hard_xray_rate = df['hard_xray_rate'].values
    suit_uv_flux = df['suit_total_flux'].values
    velc_limb_brightness = df['velc_limb_brightness'].values
    
    # 1. Hard-to-Soft Ratio Acceleration
    hr_ratio = hard_xray_rate / (soft_xray_rate + 1e-10)
    hr_ratio_velocity = np.gradient(hr_ratio, time_seconds)
    hr_ratio_acceleration = np.gradient(hr_ratio_velocity, time_seconds)
    df['hr_ratio_accel'] = hr_ratio_acceleration
    
    # 2. Neupert Effect Indicator
    cadence_seconds = 60.0
    hard_integral = np.cumsum(hard_xray_rate) * cadence_seconds
    calibration_factor = 1.0 # default
    neupert_deviation = soft_xray_rate - hard_integral * calibration_factor
    df['neupert_deviation'] = neupert_deviation
    
    # 3. Spectral Hardening Rate
    df['spectral_index_gamma'] = [-fit_spectral_index({'hard': h, 'soft': s}) for h, s in zip(hard_xray_rate, soft_xray_rate)]
    df['gamma_slope'] = df['spectral_index_gamma'].rolling('10min').apply(lambda x: np.gradient(x)[-1] if len(x)>1 else 0, raw=True)
    
    # 4. UV Brightening Lead (SUIT)
    suit_brightening_rate = np.gradient(suit_uv_flux, time_seconds)
    df['suit_brightening_rate'] = suit_brightening_rate
    df['uv_xray_lead'] = suit_brightening_rate / (soft_xray_rate + 1e-10)
    
    # 5. Coronal Loop Brightness (VELC)
    df['velc_loop_brightness_change'] = np.gradient(velc_limb_brightness, time_seconds)
    
    # 6. Wavelet-Based Transient Features
    df['wavelet_impulsive_ratio'] = df['soft_xray_rate'].rolling('10min').apply(extract_wavelet_energy, raw=True).fillna(0)
    
    # Standard stats
    df = compute_rolling_stats(df, 'soft_xray_rate')
    df = compute_rolling_stats(df, 'hard_xray_rate')
    
    df['precursor_score'] = 0.5 * df['hr_ratio_accel'].fillna(0) + 0.3 * df['uv_xray_lead'].fillna(0) + 0.2 * df['wavelet_impulsive_ratio']
    
    df = df.reset_index()
    logger.info(f"Feature engineering complete. DataFrame shape: {df.shape}")
    return df
