from __future__ import annotations

import pandas as pd
import pytest

from persian_offense_detector.inference import load_model, predict_comments
from persian_offense_detector.training import train_from_excel


def test_training_pipeline_writes_loadable_artifacts(tmp_path, sample_frame):
    dataset = tmp_path / "sample.xlsx"
    output = tmp_path / "artifacts"
    # Add exact duplicate comments to confirm that duplicate groups stay in
    # one partition rather than leaking between train and holdout.
    repeated = pd.concat([sample_frame, sample_frame.iloc[[0, 1, 2, 3]]], ignore_index=True)
    repeated.to_excel(dataset, index=False)

    summary = train_from_excel(dataset, output, cv_folds=3)

    assert summary["rows_used"] == len(repeated)
    assert summary["split"]["normalized_comment_overlap"] == 0
    assert summary["dataset_audit"]["redundant_duplicate_rows"] == 4
    assert summary["model_name"] in {"LR_Text", "LR_Combined", "RF_Text"}
    assert (output / "persian_offense_detector.joblib").is_file()
    assert (output / "cross_validation_results.csv").is_file()
    assert (output / "holdout_metrics.json").is_file()
    artifact = load_model(output / "persian_offense_detector.joblib")
    prediction = predict_comments(artifact, "یک متن برای آزمایش مدل")
    assert len(prediction) == 1


def test_training_rejects_too_small_class_counts(tmp_path):
    dataset = tmp_path / "small.xlsx"
    pd.DataFrame(
        {"comment": ["الف", "ب", "پ", "ت"], "label": ["Neutral", "Neutral", "Neutral", "Offensive"]}
    ).to_excel(dataset, index=False)
    with pytest.raises(ValueError, match="At least three examples per class"):
        train_from_excel(dataset, tmp_path / "out")
