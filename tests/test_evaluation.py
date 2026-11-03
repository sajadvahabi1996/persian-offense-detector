from __future__ import annotations

import numpy as np
import pytest

from persian_offense_detector.evaluation import create_diagnostic_plots, evaluate_classifier


class TinyClassifier:
    def predict(self, X):
        return np.asarray([0, 1, 0, 1])

    def predict_proba(self, X):
        return np.asarray([[0.9, 0.1], [0.2, 0.8], [0.7, 0.3], [0.1, 0.9]])


def test_binary_metrics_are_returned():
    metrics = evaluate_classifier(TinyClassifier(), ["a", "b", "c", "d"], [0, 1, 0, 1])
    assert metrics["accuracy"] == 1.0
    assert metrics["f1_macro"] == 1.0
    assert metrics["roc_auc"] == 1.0
    assert metrics["brier_score"] < 0.1


def test_optional_diagnostic_plots(tmp_path):
    pytest.importorskip("matplotlib")
    paths = create_diagnostic_plots(
        [0, 1, 0, 1, 0, 1, 0, 1],
        np.asarray([0.1, 0.9, 0.2, 0.8, 0.3, 0.7, 0.15, 0.85]),
        tmp_path,
    )
    assert len(paths) == 4
    assert all(path.is_file() and path.stat().st_size > 0 for path in paths)
