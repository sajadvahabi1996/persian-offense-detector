"""Scikit-learn model factories and leakage-aware model selection."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    StratifiedGroupKFold,
    StratifiedKFold,
    cross_val_score,
)
from sklearn.pipeline import FeatureUnion, Pipeline

from .text import PersianFeatureTransformer

RANDOM_STATE = 42


def _feature_union(*, include_numeric_features: bool) -> FeatureUnion:
    transformers = [
        (
            "char_tfidf",
            TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(2, 6),
                min_df=3,
                max_df=0.9,
                sublinear_tf=True,
                max_features=5000,
            ),
        )
    ]
    if include_numeric_features:
        transformers.append(("persian_features", PersianFeatureTransformer()))
    return FeatureUnion(transformer_list=transformers, n_jobs=1)


def build_candidate_models() -> dict[str, Pipeline]:
    """Build the candidate classifiers retained from the original baseline."""
    return {
        "LR_Text": Pipeline(
            [
                ("features", _feature_union(include_numeric_features=False)),
                (
                    "classifier",
                    LogisticRegression(C=1.5, max_iter=1000, random_state=RANDOM_STATE),
                ),
            ]
        ),
        "LR_Combined": Pipeline(
            [
                ("features", _feature_union(include_numeric_features=True)),
                (
                    "classifier",
                    LogisticRegression(C=1.0, max_iter=1000, random_state=RANDOM_STATE),
                ),
            ]
        ),
        "RF_Text": Pipeline(
            [
                ("features", _feature_union(include_numeric_features=False)),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=200,
                        max_depth=15,
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }


def select_model(
    candidates: Mapping[str, Pipeline],
    X_train: pd.Series,
    y_train: pd.Series,
    *,
    max_splits: int = 5,
    groups: Sequence[object] | pd.Series | None = None,
) -> tuple[str, Pipeline, pd.DataFrame]:
    """Select a candidate using CV on training data only.

    When ``groups`` is supplied, StratifiedGroupKFold keeps all rows sharing
    the same normalized comment in one fold. This prevents exact duplicate
    comments from appearing in both a fold's training and validation parts.
    """
    if len(X_train) != len(y_train):
        raise ValueError("X_train and y_train must have the same number of rows.")

    minimum_class_count = int(y_train.value_counts().min())
    if groups is None:
        n_splits = min(max_splits, minimum_class_count)
        if n_splits < 2:
            raise ValueError("At least two examples per class are required for cross-validation.")
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
        cv_groups = None
    else:
        group_values = np.asarray(groups, dtype=object)
        if len(group_values) != len(X_train):
            raise ValueError("groups must have the same number of rows as X_train.")
        class_group_counts = [
            len(set(group_values[np.asarray(y_train) == label]))
            for label in pd.unique(y_train)
        ]
        n_splits = min(max_splits, min(class_group_counts, default=0))
        if n_splits < 2:
            raise ValueError("At least two distinct groups per class are required for grouped CV.")
        cv = StratifiedGroupKFold(
            n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE
        )
        cv_groups = group_values

    rows: list[dict[str, float | str | int]] = []
    for name, estimator in candidates.items():
        scores = cross_val_score(
            estimator,
            X_train,
            y_train,
            groups=cv_groups,
            cv=cv,
            scoring="f1_macro",
            n_jobs=1,
            error_score="raise",
        )
        rows.append(
            {
                "model": name,
                "cv_f1_macro_mean": float(scores.mean()),
                "cv_f1_macro_std": float(scores.std()),
                "cv_folds": int(n_splits),
            }
        )

    results = pd.DataFrame(rows).sort_values(
        by=["cv_f1_macro_mean", "cv_f1_macro_std"],
        ascending=[False, True],
    ).reset_index(drop=True)
    best_name = str(results.iloc[0]["model"])
    return best_name, candidates[best_name], results
