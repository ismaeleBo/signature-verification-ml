"""Preprocessa CEDAR: scrive images_{gray,bin,skel}.npy e manifest.csv.

    python -m src.pipeline.preprocess
"""
from __future__ import annotations

import argparse
from pathlib import Path

from src.config import PROCESSED_DIR, RAW_DIR
from src.data.preprocessing import run


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess the CEDAR signatures")
    parser.add_argument("--raw", type=Path, default=RAW_DIR)
    parser.add_argument("--out", type=Path, default=PROCESSED_DIR)
    args = parser.parse_args()
    run(args.raw, args.out)


if __name__ == "__main__":
    main()
