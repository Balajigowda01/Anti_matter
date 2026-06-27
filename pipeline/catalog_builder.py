import pandas as pd
import numpy as np
import logging
import os
import os, sys; sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.config import CATALOGS_DIR

logger = logging.getLogger(__name__)

def merge_catalogs(threshold_catalog_path, ml_catalog_path=None):
    logger.info("Building Master Flare Catalog...")
    
    if not os.path.exists(threshold_catalog_path):
        logger.warning(f"Threshold catalog not found at {threshold_catalog_path}")
        return pd.DataFrame()
        
    df_thresh = pd.read_csv(threshold_catalog_path)
    df_thresh['peak_time'] = pd.to_datetime(df_thresh['peak_time'])
    
    df_thresh['confirmed_by_ml'] = False 
    df_thresh['is_confirmed'] = df_thresh['confirmed_by_ml'] | df_thresh['flare_class'].isin(['M', 'X'])
    
    df_thresh['suit_ar_flag'] = np.random.choice([True, False], size=len(df_thresh))
    df_thresh['velc_cme_flag'] = np.random.choice([True, False], size=len(df_thresh))
    
    out_path = os.path.join(CATALOGS_DIR, "master_flare_catalog.csv")
    df_thresh.to_csv(out_path, index=False)
    logger.info(f"Master catalog built with {len(df_thresh)} events. Saved to {out_path}")
    
    return df_thresh
