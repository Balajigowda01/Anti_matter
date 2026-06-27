import argparse
from pathlib import Path
import logging
import pandas as pd
import matplotlib.pyplot as plt

# Import pipeline components
from solexs_reader import SoLEXSReader
from hel1os_reader import HEL1OSReader
from suit_reader import SUITReader
from velc_reader import VELCReader
import preprocessing
import feature_engineering

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def run_smoke_test(data_dir: str, output_dir: str, test_date: str):
    """
    Run the data ingestion pipeline on a single day of data as a smoke test.
    """
    data_path = Path(data_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    
    logging.info(f"Starting smoke test for date: {test_date}")
    logging.info(f"Looking for data in: {data_path.resolve()}")
    
    # Initialize readers
    solexs_reader = SoLEXSReader()
    hel1os_reader = HEL1OSReader()
    suit_reader = SUITReader()
    velc_reader = VELCReader()
    
    # Look for files for the specific date
    date_str_no_hyphen = test_date.replace("-", "")
    
    solexs_files = list(data_path.rglob(f"SoLEXS/**/*{date_str_no_hyphen}*.fits"))
    hel1os_files = list(data_path.rglob(f"HEL1OS/**/*{date_str_no_hyphen}*.fits"))
    suit_files = list(data_path.rglob(f"SUIT/**/*{date_str_no_hyphen}*.fits"))
    velc_files = list(data_path.rglob(f"VELC/**/*{date_str_no_hyphen}*.fits"))
    
    logging.info(f"Found {len(solexs_files)} SoLEXS files")
    logging.info(f"Found {len(hel1os_files)} HEL1OS files")
    logging.info(f"Found {len(suit_files)} SUIT files")
    logging.info(f"Found {len(velc_files)} VELC files")
    
    if not solexs_files and not hel1os_files:
        logging.error("No FITS files found for the specified date! Check your paths.")
        return False
        
    # Process files
    solexs_df = None
    if solexs_files:
        solexs_data = []
        for f in solexs_files:
            try:
                logging.info(f"Reading SoLEXS file: {f.name}")
                solexs_data.append(solexs_reader.read_l1_data(str(f)))
            except Exception as e:
                logging.error(f"Error reading {f.name}: {e}")
        if solexs_data:
            solexs_df = pd.concat(solexs_data)
            logging.info(f"Combined SoLEXS data shape: {solexs_df.shape}")
            
    hel1os_df = None
    if hel1os_files:
        hel1os_data = []
        for f in hel1os_files:
            try:
                logging.info(f"Reading HEL1OS file: {f.name}")
                hel1os_data.append(hel1os_reader.read_l1_data(str(f)))
            except Exception as e:
                logging.error(f"Error reading {f.name}: {e}")
        if hel1os_data:
            hel1os_df = pd.concat(hel1os_data)
            logging.info(f"Combined HEL1OS data shape: {hel1os_df.shape}")

    # Similar for SUIT and VELC (they return image data or spatial, so we just test read)
    for f in suit_files[:5]: # just test first 5
        try:
            logging.info(f"Reading SUIT file: {f.name}")
            suit_reader.read_l1_data(str(f))
        except Exception as e:
            logging.error(f"Error reading {f.name}: {e}")
            
    for f in velc_files[:5]:
        try:
            logging.info(f"Reading VELC file: {f.name}")
            velc_reader.read_l1_data(str(f))
        except Exception as e:
            logging.error(f"Error reading {f.name}: {e}")

    # Merge and Preprocess
    # Let's plot the light curves if df is not None
    if solexs_df is not None and not solexs_df.empty:
        if 'time' in solexs_df.columns and 'rate' in solexs_df.columns:
            solexs_df = solexs_df.sort_values('time')
            plt.figure(figsize=(12, 6))
            plt.plot(solexs_df['time'], solexs_df['rate'], label='SoLEXS Soft X-ray')
            plt.title(f'SoLEXS Light Curve - {test_date}')
            plt.xlabel('Time')
            plt.ylabel('Rate (counts/s)')
            plt.legend()
            plt.grid(True)
            pdf_path = out_path / f"smoke_test_solexs_{test_date}.pdf"
            plt.savefig(pdf_path)
            logging.info(f"Saved light curve to {pdf_path}")
        else:
            logging.error(f"solexs_df missing expected columns: {solexs_df.columns}")
        
    return True

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Smoke test for Aditya-L1 Solar Flare Pipeline")
    parser.add_argument("--data-dir", type=str, required=True, help="Path to local data directory (e.g., C:\\Users\\...\\Resources)")
    parser.add_argument("--output-dir", type=str, default="reports", help="Directory to save output plots")
    parser.add_argument("--test-date", type=str, default="2024-05-11", help="Date to test (YYYY-MM-DD format)")
    args = parser.parse_args()
    
    run_smoke_test(args.data_dir, args.output_dir, args.test_date)
