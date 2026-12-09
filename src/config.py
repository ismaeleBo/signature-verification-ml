"""Percorsi e costanti condivisi. I percorsi sono relativi alla radice del repository."""
from pathlib import Path

RAW_DIR = Path("data/raw/cedar/signatures")
PROCESSED_DIR = Path("data/processed")
SPLITS_DIR = Path("data/splits")
SPLIT_PATH = SPLITS_DIR / "split_seed42.json"
RESULTS_DIR = Path("results")
MODELS_DIR = RESULTS_DIR / "models"      # non versionato: si rigenera dal seed
MEDIA_DIR = Path("media")

SEED = 42
