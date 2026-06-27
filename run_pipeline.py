import subprocess
import sys
import logging
import os
from pathlib import Path

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(PROJECT_ROOT, 'logs'), exist_ok=True)

logging.basicConfig(
    filename=os.path.join(PROJECT_ROOT, 'logs', 'master_run.log'),
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

PIPELINE_STEPS = [
    ("Data Validation",       "pipeline/validate_data.py"),
    ("SoLEXS Ingestion",      "pipeline/solexs_reader.py"),
    ("HEL1OS Ingestion",      "pipeline/hel1os_reader.py"),
    ("SUIT Ingestion",        "pipeline/suit_reader.py"),
    ("VELC Ingestion",        "pipeline/velc_reader.py"),
    ("Preprocessing",         "pipeline/preprocessing.py"),
    ("Image Preprocessing",   "pipeline/image_preprocessing.py"),
    ("Feature Engineering",   "pipeline/feature_engineering.py"),
    ("Verify Preprocessing",  "pipeline/verify_preprocessing.py"),
    ("Nowcasting Training",   "pipeline/nowcasting.py"),
    ("Forecasting Training",  "pipeline/forecasting.py"),
    ("Catalog Building",      "pipeline/catalog_builder.py"),
    ("Evaluation",            "pipeline/evaluate.py"),
    ("Simulation",            "pipeline/simulation.py"),
]

def main():
    print("=============================================")
    print("Aditya-L1 Solar Flare Pipeline Execution")
    print("=============================================\n")
    
    for name, script in PIPELINE_STEPS:
        script_path = os.path.join(PROJECT_ROOT, script)
        logging.info(f"STARTING: {name}")
        
        # Check if script exists
        if not os.path.exists(script_path):
            print(f"[WARN] {name} skipped: {script} not found.")
            logging.warning(f"SKIPPED: {name} ({script} not found)")
            continue
            
        print(f"[RUN] Running {name}...", end='', flush=True)
        result = subprocess.run([sys.executable, script_path], capture_output=True, text=True)
        
        if result.returncode != 0:
            logging.error(f"FAILED: {name}\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}")
            print(f"\r[FAIL] {name} FAILED - check logs/master_run.log")
            sys.exit(1)
            
        logging.info(f"COMPLETED: {name}")
        print(f"\r[OK] {name} complete!           ")

    print("\n[DONE] Full pipeline complete! Launch dashboard with:")
    print("   python dashboard/app.py")

if __name__ == "__main__":
    main()
