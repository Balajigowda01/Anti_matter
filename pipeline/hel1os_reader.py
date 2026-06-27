from pathlib import Path
import pandas as pd
import numpy as np
from astropy.io import fits
from astropy.time import Time
import logging

logger = logging.getLogger(__name__)
ADITYA_EPOCH = Time('2023-09-02T00:00:00', format='isot', scale='utc')

class HEL1OSReader:
    def __init__(self):
        pass

    def read_l1_data(self, file_path: str):
        """Read HEL1OS L1 FITS file and handle header/column quirks."""
        path = Path(file_path)
        logger.info(f"Processing HEL1OS file: {path.name}")
        
        try:
            with fits.open(str(path)) as hdul:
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
                else:
                    tstart = header.get('TSTART', 0)
                    timedel = header.get('TIMEDEL', 1.0)
                    time_col = tstart + np.arange(len(data)) * timedel

                dfs = []
                exposure_time = header.get('EXPOSURE', header.get('TIMEDEL', 1.0))

                # Look for all RATE or COUNTS columns
                rate_cols = [c for c in cols if 'RATE' in c]
                count_cols = [c for c in cols if 'COUNTS' in c]

                if not rate_cols and not count_cols:
                    # Fallback if neither found but we expect a signal
                    dfs.append(pd.DataFrame({
                        'time': time_col,
                        'rate': np.zeros_like(time_col),
                        'energy_band': '10-150keV'
                    }))
                
                for rc in rate_cols:
                    dfs.append(pd.DataFrame({
                        'time': time_col,
                        'rate': data[rc],
                        'energy_band': rc
                    }))

                for cc in count_cols:
                    dfs.append(pd.DataFrame({
                        'time': time_col,
                        'rate': data[cc] / exposure_time,
                        'energy_band': cc
                    }))

                df = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
                
                if not df.empty:
                    df['time_utc'] = (ADITYA_EPOCH.jd + df['time'] / 86400.0)
                    df['time_utc'] = Time(df['time_utc'], format='jd', scale='utc').datetime

                return df[['time', 'time_utc', 'rate', 'energy_band']]
        except Exception as e:
            logger.error(f"Error processing HEL1OS FITS {path.name}: {e}")
            return pd.DataFrame()
