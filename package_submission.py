import os
import shutil
from pathlib import Path

def generate_requirements(dest_dir):
    req_content = """# Core scientific
astropy==6.0.0
numpy==1.26.4
scipy==1.12.0
pandas==2.2.0

# Machine Learning
scikit-learn==1.4.1.post1
xgboost==2.0.3

# Signal Processing
PyWavelets==1.5.0

# Image Processing
Pillow==10.2.0

# Dashboard
dash==2.15.0
plotly==5.19.0

# Utilities
requests==2.31.0
joblib==1.3.2
python-pptx==0.6.23
netCDF4==1.6.5
sunpy==5.1.1
shap==0.44.1
pytest==8.0.0
fastapi==0.109.2
uvicorn==0.27.1
pydantic==2.6.1
plotly==5.18.0
"""
    with open(os.path.join(dest_dir, "requirements.txt"), "w") as f:
        f.write(req_content)
        
    print("Copying directories...")
    directories = [
        "pipeline", "tests", "models", "data/raw", "data/processed", 
        "catalogs", "logs", "docs", "reports", "dashboard", 
        "final_checks", "audit", "wheels", "demo", "api"
    ]
    for d in directories:
        src = d
        dst = os.path.join(dest_dir, d)
        if os.path.exists(src):
            shutil.copytree(src, dst, dirs_exist_ok=True)
            print(f"  Copied {d}/")
            
    print("Copying files...")
    files = [
        "run_pipeline.py", "package_submission.py", 
        "freeze_environment.py", "COMPETITION_DAY.md",
        "generate_manifest.py"
    ]
    for f in files:
        if os.path.exists(f):
            shutil.copy(f, dest_dir)
            print(f"  Copied {f}")
            
    print(f"\nSubmission packaged successfully in {dest_dir.resolve()}! ✅")

def package_submission():
    dest_dir = Path("solar_flare_submission")
    
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    dest_dir.mkdir(parents=True)
    
    # Generate requirements
    generate_requirements(dest_dir)
    # Copy single files
    files_to_copy = ['run_pipeline.py', 'README.md']
    for f in files_to_copy:
        src_f = src_dir / f
        if src_f.exists() and src_f.is_file():
            shutil.copy(src_f, dest_dir / f)
            print(f"Copied {f}")
            
    print(f"\nSubmission packaged successfully in {dest_dir.resolve()}! ✅")

if __name__ == "__main__":
    package_submission()
