import subprocess
from pathlib import Path

def freeze_for_offline():
    """
    Download all dependencies as wheel files.
    """
    wheels_dir = Path('wheels/')
    wheels_dir.mkdir(exist_ok=True)
    
    print("📦 Downloading all wheels for offline installation...")
    try:
        subprocess.run([
            'pip', 'download',
            '-r', 'requirements.txt',
            '-d', str(wheels_dir),
            '--platform', 'win_amd64',
            '--python-version', '310',
            '--only-binary=:all:'
        ], check=True)
        print(f"✅ Wheels saved to {wheels_dir}/")
    except Exception as e:
        print(f"Failed to download wheels (perhaps missing requirements.txt?): {e}")
    
    wheels = list(wheels_dir.glob('*.whl'))
    print(f"   Total wheels: {len(wheels)}")

def verify_offline_readiness():
    required = [
        # Models
        'models/nowcast_rf.pkl',
        'models/nowcast_xgb.pkl', 
        'models/forecaster_lstm_best.pt',
        'models/optimal_thresholds.json',
        'models/solexs_calibration.json',
        # Demo data
        'demo/demo_events/event_X_class.parquet',
        'demo/demo_events/event_M_class.parquet',
        'demo/demo_events/event_C_class.parquet',
        # Presentation
        'docs/BAH2026_SolarFlare_Presentation.pptx',
        # Reports
        'reports/hackathon_summary.pdf',
        'reports/evaluation_report.pdf',
        # Dashboard assets
        'dashboard/assets/alert.wav',
    ]
    
    print("\n🔍 OFFLINE READINESS CHECK")
    print("=" * 50)
    all_ok = True
    for path in required:
        exists = Path(path).exists()
        size = Path(path).stat().st_size if exists else 0
        status = "✅" if exists and size > 0 else "❌"
        if not exists or size == 0:
            all_ok = False
        print(f"  {status} {path} ({size:,} bytes)")
    
    print("=" * 50)
    if all_ok:
        print("✅ SYSTEM IS OFFLINE-READY")
    else:
        print("❌ MISSING FILES — DO NOT LEAVE FOR VENUE YET")
    return all_ok

if __name__ == "__main__":
    freeze_for_offline()
    verify_offline_readiness()
