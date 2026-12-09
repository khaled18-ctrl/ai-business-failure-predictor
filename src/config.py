from pathlib import Path
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DATA_PATH = BASE_DIR / "data" / "raw" / "american_bankruptcy_dataset.csv"
PROCESSED_DATA_PATH = BASE_DIR / "data" / "processed" / "featured_data.csv"

MODELS_DIR = BASE_DIR / "models"
FIGURES_DIR = BASE_DIR / "reports" / "figures"

for folder in [PROCESSED_DATA_PATH.parent, MODELS_DIR, FIGURES_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42


def signed_log_array(arr):
    return np.sign(arr) * np.log1p(np.abs(arr))
