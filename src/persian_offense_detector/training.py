"""End-to-end training orchestration with duplicate-aware evaluation."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import GroupShuffleSplit

from . import __version__
from .data import load_dataset
from .evaluation import create_diagnostic_plots, evaluate_classifier, write_metrics
from .modeling import RANDOM_STATE, build_candidate_models, select_model


def _group_aware_holdout_split(
    X: pd.Series,
    y: pd.Series,
    *,
    test_size: float,
    n_candidates: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    """Find a deterministic group split close to the requested size and class mix.

    Exact normalized-comment duplicates are treated as one group, ensuring
    that copies of the same comment cannot occur in both train and holdout.
    Several GroupShuffleSplit candidates are scored by their row-count and
    positive-class prevalence deviations; the best candidate is selected.
    """
    groups = X.astype(str).to_numpy()
    overall_positive_rate = float(y.mean())
    splitter = GroupShuffleSplit(
        n_splits=n_candidates,
        test_size=test_size,
        random_state=RANDOM_STATE,
    )

    best: tuple[float, np.ndarray, np.ndarray] | None = None
    for train_indices, test_indices in splitter.split(X, y, groups):
        y_test = y.iloc[test_indices]
        if y.iloc[train_indices].nunique() < 2 or y_test.nunique() < 2:
            continue
        actual_test_size = len(test_indices) / len(X)
        size_error = abs(actual_test_size - test_size)
        prevalence_error = abs(float(y_test.mean()) - overall_positive_rate)
        score = size_error + (2.0 * prevalence_error)
        if best is None or score < best[0]:
            best = (score, train_indices, test_indices)

    if best is None:
        raise ValueError("Could not create a group-aware holdout containing both classes.")

    train_indices, test_indices = best[1], best[2]
    train_groups = set(groups[train_indices])
    test_groups = set(groups[test_indices])
    if train_groups.intersection(test_groups):
        raise RuntimeError("Internal split error: normalized comments overlap across partitions.")
    return train_indices, test_indices


def _dataset_audit(frame: pd.DataFrame) -> dict[str, int]:
    group_sizes = frame.groupby("comment_clean", sort=False).size()
    labels_per_group = frame.groupby("comment_clean", sort=False)["y"].nunique()
    repeated_groups = group_sizes[group_sizes > 1]
    conflicting_groups = labels_per_group[labels_per_group > 1]
    return {
        "rows_used": int(len(frame)),
        "unique_normalized_comments": int(group_sizes.size),
        "repeated_comment_groups": int(len(repeated_groups)),
        "redundant_duplicate_rows": int((repeated_groups - 1).sum()),
        "conflicting_label_groups": int(len(conflicting_groups)),
        "rows_in_conflicting_label_groups": int(
            group_sizes.reindex(conflicting_groups.index).sum()
        ),
    }


def train_from_excel(
    data_path: str | Path,
    output_dir: str | Path = "artifacts",
    *,
    test_size: float = 0.2,
    cv_folds: int = 5,
    make_plots: bool = False,
) -> dict[str, Any]:
    """Train, select, and evaluate while grouping identical normalized comments."""
    if not 0.1 <= test_size <= 0.4:
        raise ValueError("test_size must be between 0.10 and 0.40.")
    if cv_folds < 2:
        raise ValueError("cv_folds must be at least 2.")

    frame = load_dataset(data_path)
    class_counts = frame["y"].value_counts()
    if int(class_counts.min()) < 3:
        raise ValueError(
            "At least three examples per class are required for a holdout split and cross-validation."
        )

    X = frame["comment_clean"]
    y = frame["y"]
    train_indices, test_indices = _group_aware_holdout_split(
        X, y, test_size=test_size
    )
    X_train, X_test = X.iloc[train_indices], X.iloc[test_indices]
    y_train, y_test = y.iloc[train_indices], y.iloc[test_indices]

    candidates = build_candidate_models()
    best_name, best_model, cv_results = select_model(
        candidates,
        X_train,
        y_train,
        max_splits=cv_folds,
        groups=X_train,
    )
    best_model.fit(X_train, y_train)
    metrics = evaluate_classifier(best_model, X_test, y_test)
    probabilities = best_model.predict_proba(X_test)[:, 1]

    destination = Path(output_dir).expanduser()
    destination.mkdir(parents=True, exist_ok=True)

    split_audit = {
        "strategy": "GroupShuffleSplit; best of 128 candidates",
        "group_key": "normalized_comment",
        "requested_test_size": float(test_size),
        "actual_test_size": float(len(test_indices) / len(frame)),
        "train_unique_comments": int(X_train.nunique()),
        "test_unique_comments": int(X_test.nunique()),
        "normalized_comment_overlap": int(
            len(set(X_train.astype(str)).intersection(set(X_test.astype(str))))
        ),
    }
    dataset_audit = _dataset_audit(frame)

    artifact = {
        "model": best_model,
        "model_name": best_name,
        "package_version": __version__,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "sklearn_version": sklearn.__version__,
        "label_mapping": {"Neutral": 0, "Offensive": 1},
        "input_schema": {"text_column": "comment", "label_column": "label"},
        "selection_metric": "mean stratified group cross-validation macro F1 on training split",
        "split_strategy": split_audit,
        "dataset_audit": dataset_audit,
        "holdout_metrics": metrics,
    }
    model_path = destination / "persian_offense_detector.joblib"
    joblib.dump(artifact, model_path)

    cv_results.to_csv(destination / "cross_validation_results.csv", index=False)
    write_metrics(metrics, destination / "holdout_metrics.json")

    if make_plots:
        create_diagnostic_plots(y_test, probabilities, destination / "plots")

    summary = {
        "model_name": best_name,
        "model_path": str(model_path),
        "rows_used": int(len(frame)),
        "dataset_audit": dataset_audit,
        "split": split_audit,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "class_counts": {str(key): int(value) for key, value in class_counts.items()},
        "cv_results": cv_results.to_dict(orient="records"),
        "holdout_metrics": metrics,
    }
    (destination / "training_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary
