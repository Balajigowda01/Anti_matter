from pathlib import Path
import numpy as np
from astropy.io import fits
from astropy.time import Time
import logging

logger = logging.getLogger(__name__)

class VELCReader:
    def __init__(self):
        pass

    def read_l1_data(self, file_path: str):
        """Read VELC L1 FITS image/slit and extract features."""
        path = Path(file_path)
        logger.info(f"Processing VELC FITS: {path.name}")
        
        try:
            with fits.open(str(path)) as hdul:
                header = hdul[0].header
                data = hdul[0].data
                
                if data is None and len(hdul) > 1:
                    data = hdul[1].data
                    header.update(hdul[1].header)
                    
                if data is None:
                    return None
                    
                date_obs = header.get('DATE-OBS', '2023-09-02T00:00:00')
                time_utc = Time(date_obs, format='isot', scale='utc').datetime
                scattered_light_flag = header.get('SCAT_LGT', False)

                # Determine if it's imaging or slit mode
                # Slit mode usually has a specific INSTRUME or NAXIS dimension (e.g. highly rectangular)
                instrume = header.get('INSTRUME', '')
                obs_mode = header.get('OBS_MODE', '')
                
                cme_proxy = 0.0
                
                # Check auto-detect heuristics
                if 'SLIT' in obs_mode.upper() or 'SLIT' in instrume.upper() or (len(data.shape) == 2 and data.shape[1] > 4 * data.shape[0]):
                    # Slit data: axis0 = spatial, axis1 = wavelength
                    # Collapse along wavelength axis
                    collapsed = np.nansum(data, axis=1)
                    cme_proxy = np.nanmax(collapsed) # just taking peak spatial brightness as a proxy
                else:
                    # Imaging mode
                    if len(data.shape) >= 2:
                        h, w = data.shape[-2:]
                        margin = int(min(h, w) * 0.1)
                        if margin > 0:
                            top = data[..., :margin, :]
                            bottom = data[..., -margin:, :]
                            left = data[..., margin:-margin, :margin]
                            right = data[..., margin:-margin, -margin:]
                            
                            limb_pixels = np.concatenate([
                                top.flatten(), 
                                bottom.flatten(), 
                                left.flatten(), 
                                right.flatten()
                            ])
                            cme_proxy = np.nanmean(limb_pixels)
                
                return {
                    'time_utc': time_utc,
                    'velc_limb_brightness': cme_proxy,
                    'scattered_light_flag': scattered_light_flag,
                    'image_data': data
                }
        except Exception as e:
            logger.error(f"Error processing VELC FITS {path.name}: {e}")
            return None
