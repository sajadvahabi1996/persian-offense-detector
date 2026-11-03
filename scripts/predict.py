"""Convenience entry point for predict."""

import sys

from persian_offense_detector.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["predict", *sys.argv[1:]]))
