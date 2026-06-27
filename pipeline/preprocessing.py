import pandas as pd
import numpy as np
import pywt
import logging
import os

logger = logging.getLogger(__name__)

def check_hel1os_spike(time_idx, df_hel1os):
    """Check if hard x-ray simultaneously spikes at time_idx."""
    if df_hel1os is None or df_hel1os.empty:
        return False
    try:
        t = df_hel1os.index.get_indexer([time_idx], method='nearest')[0]
        # Just check if value is unusually high compared to local median
        val = df_hel1os.iloc[t]['hard_xray_rate']
        local_med = df_hel1os['hard_xray_rate'].iloc[max(0, t-5):min(len(df_hel1os), t+6)].median()
        return val > local_med * 2
    except:
        return False

def remove_cosmic_rays(df, col_name, df_hel1os=None, window='5min'):
    """
    Cosmic ray spike protection.
    A cosmic ray spike lasts 1-2 bins and has no corresponding rise in hard x-ray.
    """
    logger.info(f"Removing cosmic rays from {col_name}...")
    rolling = df[col_name].rolling(window=window, center=True)
    median = rolling.median()
    mad = rolling.apply(lambda x: np.median(np.abs(x - np.median(x))))
    
    spike_mask = np.abs(df[col_name] - median) > (5 * mad)
    
    # Check spikes for cosmic ray vs real flare
    real_flare_mask = np.zeros_like(spike_mask)
    for idx, (t, is_spike) in enumerate(spike_mask.items()):
        if is_spike:
            # Check duration (1-2 bins)
            start = max(0, idx - 2)
            end = min(len(spike_mask), idx + 3)
            spike_duration = spike_mask.iloc[start:end].sum()
            
            hard_simult = check_hel1os_spike(t, df_hel1os) if df_hel1os is not None else False
            
            if spike_duration > 2 or hard_simult:
                real_flare_mask[idx] = True # real event
                
    cr_mask = spike_mask & ~real_flare_mask
    logger.info(f"Detected {cr_mask.sum()} cosmic rays and {real_flare_mask.sum()} real flare points.")
    
    df_clean = df.copy()
    df_clean.loc[cr_mask, col_name] = np.nan
    df_clean[col_name] = df_clean[col_name].interpolate(method='linear')
    return df_clean

def handle_gaps(df, col_name):
    """Interpolate gaps. If gap during rising trend, extrapolate FRED. (Simplified linear here)"""
    return df[col_name].interpolate(method='time', limit=60)

def wavelet_denoise(data, wavelet='db4', level=4):
    if len(data) < 2**level:
        return data
    coeff = pywt.wavedec(data, wavelet, mode="per")
    sigma = np.median(np.abs(coeff[-1])) / 0.6745
    uthresh = sigma * np.sqrt(2 * np.log(len(data)))
    coeff[1:] = [pywt.threshold(i, value=uthresh, mode="soft") for i in coeff[1:]]
    rec = pywt.waverec(coeff, wavelet, mode="per")
    return rec[:len(data)]

def preprocess_timeseries(df, col_name, df_hel1os=None, is_xray=True):
    if df is None or df.empty:
        return pd.DataFrame()
        
    if 'time_utc' in df.columns:
        df = df.set_index('time_utc')
    df = df.sort_index()
    
    cadence = '1min'
    df_res = df.resample(cadence).mean()
    
    # Gap handling
    df_res[col_name] = handle_gaps(df_res, col_name)
    
    if is_xray:
        df_res = remove_cosmic_rays(df_res, col_name, df_hel1os=df_hel1os)
    
    # Denoise
    valid_mask = ~df_res[col_name].isna()
    if valid_mask.sum() > 11:
        temp_data = df_res[col_name].fillna(0).values
        wavelet_smoothed = wavelet_denoise(temp_data)
        df_res[col_name] = wavelet_smoothed
        df_res.loc[~valid_mask, col_name] = np.nan
        
    return df_res

def merge_and_align(df_solexs, df_hel1os, df_suit, df_velc):
    """
    Merge multiple instruments on 1-minute grid.
    Includes missing instrument fallback logic.
    """
    logger.info("Merging and aligning data streams...")
    
    # Start with SoLEXS
    if df_solexs is None or df_solexs.empty:
        logger.critical("SoLEXS missing! Switching to FORECASTING-ONLY mode.")
        # create dummy index based on others
        if df_suit is not None and not df_suit.empty:
            base_idx = df_suit.index
        elif df_hel1os is not None and not df_hel1os.empty:
            base_idx = df_hel1os.index
        else:
            return pd.DataFrame()
        merged = pd.DataFrame(index=base_idx)
        merged['soft_xray_rate'] = 0.0
    else:
        merged = df_solexs.copy()
        
    if df_hel1os is not None and not df_hel1os.empty:
        merged = merged.join(df_hel1os[['hard_xray_rate']], how='outer')
    else:
        logger.warning("HEL1OS missing. Disabling hard X-ray features. Alert threshold will increase.")
        merged['hard_xray_rate'] = 0.0
        merged['SOFT_ONLY'] = True

    if df_suit is not None and not df_suit.empty:
        merged = merged.join(df_suit[['suit_total_flux']], how='outer')
    else:
        logger.warning("SUIT missing. Disabling SUIT features.")
        merged['suit_total_flux'] = 0.0
        
    if df_velc is not None and not df_velc.empty:
        merged = merged.join(df_velc[['velc_limb_brightness']], how='outer')
    else:
        merged['velc_limb_brightness'] = 0.0
        
    merged = merged.resample('1min').mean().interpolate(method='time', limit=10)
    merged = merged.fillna(0)
    
    return merged
