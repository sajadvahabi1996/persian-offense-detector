"""Backward-compatible entry point for the original training script.

Run from the repository root:
    python src/train_offense_model.py --data data/ParsOffensive.xlsx
"""

import sys

from persian_offense_detector.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["train", *sys.argv[1:]]))
