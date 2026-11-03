from __future__ import annotations

import joblib
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from persian_offense_detector.inference import load_model, predict_comments


def fitted_tiny_model():
    model = Pipeline(
        [
            ("tfidf", TfidfVectorizer(analyzer="char", ngram_range=(1, 2))),
            ("classifier", LogisticRegression()),
        ]
    )
    model.fit(
        ["متن خوب و مناسب", "سلام بسیار عالی", "متن بد و نامناسب", "رفتار توهین آمیز"],
        [0, 0, 1, 1],
    )
    return model


def test_save_and_load_model_round_trip(tmp_path):
    path = tmp_path / "model.joblib"
    joblib.dump({"model": fitted_tiny_model(), "model_name": "test"}, path)
    artifact = load_model(path)
    result = predict_comments(artifact, "متن خوب و مناسب")
    assert len(result) == 1
    assert result[0]["label"] in {"Neutral", "Offensive"}
    assert 0 <= result[0]["offensive_probability"] <= 1


def test_predict_rejects_empty_comment():
    with pytest.raises(ValueError, match="must not be empty"):
        predict_comments(fitted_tiny_model(), "   ")
