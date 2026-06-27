import os

# Data directories based on user input
HEL1OS_DIR = r"C:\Users\BALAJI\Desktop\Anti_matter\Resources\HEL1OS"
SOLEXS_DIR = r"C:\Users\BALAJI\Desktop\Anti_matter\Resources\SoLEXS"

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Folders to store downloaded/processed data
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
SUIT_DIR = os.path.join(DATA_DIR, "raw", "suit")
VELC_DIR = os.path.join(DATA_DIR, "raw", "velc")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
UPSCALED_DIR = os.path.join(DATA_DIR, "upscaled")

MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
CATALOGS_DIR = os.path.join(PROJECT_ROOT, "catalogs")
LOGS_DIR = os.path.join(PROJECT_ROOT, "logs")

# Ensure all directories exist
for d in [SUIT_DIR, VELC_DIR, PROCESSED_DIR, UPSCALED_DIR, MODELS_DIR, CATALOGS_DIR, LOGS_DIR]:
    os.makedirs(d, exist_ok=True)
