"""Command-line interface for model training and inference."""

from __future__ import annotations

import argparse
import json
import sys

from .inference import load_model, predict_comments
from .training import train_from_excel


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="persian-offense-detector",
        description="Train and run a Persian offensive-comment text classifier.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Train and evaluate from an Excel dataset.")
    train_parser.add_argument("--data", default="data/ParsOffensive.xlsx", help="Excel input path.")
    train_parser.add_argument("--output-dir", default="artifacts", help="Artifact output directory.")
    train_parser.add_argument("--test-size", type=float, default=0.2)
    train_parser.add_argument("--cv-folds", type=int, default=5)
    train_parser.add_argument("--plots", action="store_true", help="Write diagnostic plots (requires requirements-viz.txt).")

    predict_parser = subparsers.add_parser("predict", help="Classify one or more comments.")
    predict_parser.add_argument("--model", default="artifacts/persian_offense_detector.joblib")
    predict_parser.add_argument("comments", nargs="+", help="Comment text to classify.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "train":
            result = train_from_excel(
                args.data,
                args.output_dir,
                test_size=args.test_size,
                cv_folds=args.cv_folds,
                make_plots=args.plots,
            )
            print(json.dumps(result, ensure_ascii=False, indent=2))
        else:
            artifact = load_model(args.model)
            print(json.dumps(predict_comments(artifact, args.comments), ensure_ascii=False, indent=2))
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
