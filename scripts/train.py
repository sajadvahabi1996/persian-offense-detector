"""Convenience entry point for train."""

import sys

from persian_offense_detector.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["train", *sys.argv[1:]]))
