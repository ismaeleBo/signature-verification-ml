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


def siamese_prefix(platform_name: str, attempt: int) -> str:
    """Prefix of the siamese-network result files: phase5-[cuda-][attempt1-], no platform tag on the Mac."""
    tag = "" if platform_name == "mps" else f"{platform_name}-"
    return f"phase5-{tag}" + ("" if attempt == 2 else "attempt1-")
