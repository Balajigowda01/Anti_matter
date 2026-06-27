import os
import sys
from pathlib import Path
import pandas as pd
import subprocess
import time

def run_audit():
    print("========================================")
    print(" PRE-SUBMISSION AUDIT")
    print("========================================")
    
    passed = True
    
    # 1. Scan for lossy images
    print("Checking for lossy images in data dirs...")
    lossy_found = False
    for data_dir in ['data/processed', 'data/upscaled']:
        p = Path(data_dir)
        if p.exists():
            lossy_files = list(p.rglob("*.jpg")) + list(p.rglob("*.png"))
            if lossy_files:
                lossy_found = True
                print(f"❌ FAIL: Lossy files found in {data_dir}: {[f.name for f in lossy_files]}")
    if not lossy_found:
        print("✅ PASS: No lossy images found.")
    else:
        passed = False
        
    # 2. Verify models
    print("\nChecking models...")
    required_models = ['nowcast_rf.pkl', 'nowcast_xgb.pkl', 'forecaster_lstm_best.pt', 'optimal_thresholds.json']
    models_dir = Path("models")
    if not models_dir.exists():
        print("❌ FAIL: models directory not found.")
        passed = False
    else:
        for rm in required_models:
            if not (models_dir / rm).exists():
                print(f"❌ FAIL: Missing model {rm}")
                passed = False
            else:
                print(f"✅ PASS: Found {rm}")
                
    # 3. Verify catalogs
    print("\nChecking catalogs...")
    catalog_file = Path("catalogs/master_flare_catalog.csv")
    if not catalog_file.exists():
        print("❌ FAIL: Missing master_flare_catalog.csv")
        passed = False
    else:
        try:
            df = pd.read_csv(catalog_file)
            if len(df) == 0:
                print("❌ FAIL: master_flare_catalog.csv is empty")
                passed = False
            else:
                print(f"✅ PASS: Catalog has {len(df)} rows")
        except:
            print("❌ FAIL: Could not read catalog")
            passed = False
            
    # 4. Verify reports
    print("\nChecking reports...")
    required_reports = ['evaluation_report.pdf', 'hackathon_summary.pdf']
    reports_dir = Path("reports")
    if not reports_dir.exists():
        print("❌ FAIL: reports directory not found.")
        passed = False
    else:
        for rr in required_reports:
            if not (reports_dir / rr).exists():
                print(f"❌ FAIL: Missing report {rr}")
                passed = False
            else:
                print(f"✅ PASS: Found {rr}")
                
    # 5. Verify logs
    print("\nChecking logs...")
    log_file = Path("logs/master_run.log")
    if not log_file.exists():
        print("⚠️ WARN: logs/master_run.log missing")
    else:
        with open(log_file, 'r') as f:
            lines = f.readlines()
            if lines and "Pipeline complete" not in lines[-1]:
                print("⚠️ WARN: Last log line is not 'Pipeline complete'")
            else:
                print("✅ PASS: Log file valid")
                
    # 6. Run dashboard test
    print("\nChecking dashboard stability...")
    dash_path = Path("dashboard/app.py")
    if not dash_path.exists():
        print("❌ FAIL: dashboard/app.py not found")
        passed = False
    else:
        # Run dashboard in background for 5 seconds
        process = subprocess.Popen([sys.executable, str(dash_path), "--demo"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        time.sleep(5)
        if process.poll() is not None: # process ended
            _, err = process.communicate()
            print(f"❌ FAIL: Dashboard crashed: {err.decode()}")
            passed = False
        else:
            process.terminate()
            print("✅ PASS: Dashboard runs without crashing")
            
    print("========================================")
    if passed:
        print("SUBMISSION READY ✅")
    else:
        print("SUBMISSION NOT READY ❌ [See reasons above]")

if __name__ == "__main__":
    run_audit()
