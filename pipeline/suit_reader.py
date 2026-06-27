from pathlib import Path
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.time import Time
import logging

logger = logging.getLogger(__name__)

class SUITReader:
    def __init__(self):
        pass

    def read_l1_data(self, file_path: str):
        """Read SUIT L1 FITS image and handle extension quirks."""
        path = Path(file_path)
        logger.info(f"Processing SUIT Image: {path.name}")
        
        try:
            with fits.open(str(path)) as hdul:
                # Quirk: SUIT images may be in extension 1 (SCI) not extension 0
                header = hdul[0].header
                data = hdul[0].data
                
                if data is None or (isinstance(data, np.ndarray) and data.size <= 1):
                    if len(hdul) > 1:
                        data = hdul[1].data
                        header.update(hdul[1].header)
                
                if data is None:
                    logger.error(f"No image data found in {path.name}")
                    return None
                    
                date_obs = header.get('DATE-OBS', '2023-09-02T00:00:00')
                exptime = header.get('EXPTIME', 1.0)
                
                # Quirk: Parse FILTER keyword
                filter_name = header.get('FILTER', 'NB03')
                wavelength = header.get('WAVELNTH', 2830)
                calib_factor = header.get('CALIB_FAC', 1.0)
                
                time_utc = Time(date_obs, format='isot', scale='utc').datetime
                
                # Image data is stored and spatial brightness collapsed for feature engineering
                flux_data = (data / float(exptime)) * float(calib_factor)
                total_flux = np.nansum(flux_data)
                
                mean_flux = np.nanmean(flux_data)
                std_flux = np.nanstd(flux_data)
                ar_threshold = mean_flux + 3 * std_flux
                
                bright_pixels = flux_data[flux_data > ar_threshold]
                ar_intensity = np.nanmax(bright_pixels) if len(bright_pixels) > 0 else 0.0
                ar_area = len(bright_pixels)
                
                return {
                    'time_utc': time_utc,
                    'suit_total_flux': total_flux,
                    'suit_ar_intensity': ar_intensity,
                    'suit_ar_area': ar_area,
                    'filter': filter_name,
                    'wavelength': wavelength,
                    'image_data': data  # Store channel/image info alongside
                }
        except Exception as e:
            logger.error(f"Error processing SUIT FITS {path.name}: {e}")
            return None
