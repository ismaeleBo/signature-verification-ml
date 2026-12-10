"""Shared paths and constants. Paths are relative to the repository root."""
from pathlib import Path

RAW_DIR = Path("data/raw/cedar/signatures")
PROCESSED_DIR = Path("data/processed")
SPLITS_DIR = Path("data/splits")
SPLIT_PATH = SPLITS_DIR / "split_seed42.json"
RESULTS_DIR = Path("results")
MODELS_DIR = RESULTS_DIR / "models"      # untracked: regenerated from the seed
MEDIA_DIR = Path("media")

SEED = 42
