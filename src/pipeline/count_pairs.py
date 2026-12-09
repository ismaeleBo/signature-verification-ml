"""Genera le coppie, verifica il protocollo e scrive results/conteggi-coppie.csv.

    python -m src.pipeline.count_pairs
"""
from __future__ import annotations

import argparse
from pathlib import Path

from src.config import RESULTS_DIR, SPLIT_PATH
from src.data import pairs
from src.data.splits import load_split
from src.tables import write_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Pair generation and protocol checks")
    parser.add_argument("--split", type=Path, default=SPLIT_PATH)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-pairs", type=int, default=None,
                        help="training pairs in total; default: all positives x2")
    args = parser.parse_args()

    split = load_split(args.split)
    pools = pairs.all_training_pairs(split)
    train = pairs.sample_from_pools(pools, seed=args.seed, n_pairs=args.n_pairs)
    val = pairs.eval_decisions(split, "val", seed=args.seed)
    test = pairs.eval_decisions(split, "test", seed=args.seed)

    pairs.verify(split, train, val, test)
    rows = pairs.count_report(split, pools, train, val, test)
    RESULTS_DIR.mkdir(exist_ok=True)
    write_csv(rows, RESULTS_DIR / "conteggi-coppie.csv")


if __name__ == "__main__":
    main()
