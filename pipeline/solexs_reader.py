import gzip
from pathlib import Path
import pandas as pd
import numpy as np
from astropy.io import fits
from astropy.time import Time
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

ADITYA_EPOCH = Time('2023-09-02T00:00:00', format='isot', scale='utc')

class SoLEXSReader:
    def __init__(self):
        pass

    def read_l1_data(self, file_path: str):
        """Read SoLEXS L1 FITS file and handle header/column quirks."""
        path = Path(file_path)
        logger.info(f"Processing SoLEXS file: {path.name}")
        
        try:
            if path.suffix == '.gz':
                open_func = gzip.open
                mode = 'rb'
            else:
                open_func = open
                mode = 'rb'
                
            with open_func(str(path), mode) as f:
                with fits.open(f) as hdul:
                    # Find SCI extension
                    ext = 1
                    for i, hdu in enumerate(hdul):
                        if hdu.name in ['SCI', 'RATE'] or (hdu.data is not None and len(hdu.data) > 10):
                            ext = i
                            break
                    data = hdul[ext].data
                    header = hdul[ext].header
                    
                    if data is None:
                        raise ValueError(f"No valid data found in {path.name}")

                    cols = data.columns.names
                    
                    # Quirk: TIME column
                    if 'TIME' in cols:
                        time_col = data['TIME']
                    elif 'T' in cols:
                        time_col = data['T']
                    elif 'TIME_SEC' in cols:
                        time_col = data['TIME_SEC']
                    else:
                        tstart = header.get('TSTART', 0)
                        timedel = header.get('TIMEDEL', 1.0)
                        time_col = tstart + np.arange(len(data)) * timedel

                    # Quirk: RATE vs COUNTS
                    if 'RATE' in cols:
                        rate_col = data['RATE']
                    elif 'COUNTS' in cols:
                        timedel = header.get('TIMEDEL')
                        if not timedel:
                            if len(time_col) > 1:
                                timedel = np.median(np.diff(time_col))
                            else:
                                timedel = 1.0
                        rate_col = data['COUNTS'] / timedel
                    else:
                        rate_col = np.zeros_like(time_col)

                    # Determine energy band or hardcode 1 for now if single LC
                    if 'CHANNEL' in cols:
                        band = data['CHANNEL']
                    else:
                        band = 0

                    df = pd.DataFrame({
                        'time': time_col,
                        'rate': rate_col,
                        'energy_band': band
                    })
                    
                    df['time_utc'] = (ADITYA_EPOCH.jd + df['time'] / 86400.0)
                    df['time_utc'] = Time(df['time_utc'], format='jd', scale='utc').datetime

                    return df[['time', 'time_utc', 'rate', 'energy_band']]
        except Exception as e:
            logger.error(f"Error processing SoLEXS LC {path.name}: {e}")
            return pd.DataFrame()
