import astropy.io.fits as fits
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class SmokeTestTriage:
    def __init__(self, logs_dir="logs"):
        self.logs_dir = Path(logs_dir)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        
    def triage_exception(self, filepath: str):
        """CHECK 1: If a reader throws an exception."""
        logger.info(f"Triaging exception for {filepath}")
        try:
            info_dump = self.logs_dir / "fits_header_dump.txt"
            with open(info_dump, "w") as f:
                with fits.open(filepath) as hdul:
                    f.write(f"HDU Info for {filepath}:\n")
                    # Capture astropy info output
                    hdul.info(output=f)
                    
                    f.write("\nPrimary Header Keywords:\n")
                    for k, v in hdul[0].header.items():
                        f.write(f"{k}: {v}\n")
                        
                    if len(hdul) > 1:
                        f.write("\nExtension 1 Header Keywords:\n")
                        for k, v in hdul[1].header.items():
                            f.write(f"{k}: {v}\n")
            logger.info(f"Saved FITS header dump to {info_dump}. Inspect to apply fix in reader.")
        except Exception as e:
            logger.error(f"Failed to triage FITS file: {e}")

    def check_temporal_alignment(self, df):
        """CHECK 3: Temporal alignment check"""
        logger.info("Checking temporal alignment across instruments...")
        if 'time_utc' not in df.columns:
            logger.error("No time_utc column found.")
            return False
            
        # Example pseudo-check
        # Look for gaps or mismatched starts if one instrument is strictly NaNs while others are populated
        if 'soft_xray_rate' in df.columns and 'hard_xray_rate' in df.columns:
            soft_valid = df['soft_xray_rate'].notna()
            hard_valid = df['hard_xray_rate'].notna()
            # If they are mostly misaligned
            if (soft_valid & hard_valid).sum() == 0 and soft_valid.sum() > 0 and hard_valid.sum() > 0:
                logger.warning("SoLEXS and HEL1OS seem completely misaligned. Check epoch reference!")
                return False
        return True

if __name__ == "__main__":
    logger.info("Run SmokeTestTriage.triage_exception(filepath) if a FITS file fails to load.")
