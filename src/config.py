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
TRAINING_SEEDS = (SEED, 1042, 2042)   # spaced apart: epoch e draws its pairs with seed + e


def siamese_prefix(platform_name: str, attempt: int, seed: int = SEED) -> str:
    """Prefix of the siamese-network result files for a platform, an attempt and a training seed."""
    tag = "" if platform_name == "mps" else f"{platform_name}-"
    seed_tag = "" if seed == SEED else f"seed{seed}-"
    return f"phase5-{tag}{seed_tag}" + ("" if attempt == 2 else "attempt1-")


def siamese_checkpoint(platform_name: str, attempt: int, seed: int = SEED) -> Path:
    """Checkpoint of the siamese network for a platform, an attempt and a training seed."""
    name = ("siamese_cnn" + ("" if platform_name == "mps" else f"_{platform_name}")
            + ("" if seed == SEED else f"_seed{seed}") + ("" if attempt == 2 else "_attempt1"))
    return MODELS_DIR / f"{name}.pt"


def finetuned_resnet_prefix(platform_name: str, seed: int = SEED) -> str:
    """Prefix of the fine-tuned ResNet result files for a platform and a training seed."""
    tag = "" if platform_name == "mps" else f"{platform_name}-"
    return f"finetuned-resnet-{tag}" + ("" if seed == SEED else f"seed{seed}-")


def finetuned_resnet_checkpoint(platform_name: str, seed: int = SEED) -> Path:
    """Checkpoint of the fine-tuned ResNet for a platform and a training seed."""
    name = ("finetuned_resnet" + ("" if platform_name == "mps" else f"_{platform_name}")
            + ("" if seed == SEED else f"_seed{seed}"))
    return MODELS_DIR / f"{name}.pt"
