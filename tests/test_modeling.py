from __future__ import annotations


from persian_offense_detector.modeling import build_candidate_models, select_model


def test_candidate_model_set_is_stable():
    assert set(build_candidate_models()) == {"LR_Text", "LR_Combined", "RF_Text"}


def test_select_model_uses_training_data_and_returns_cv_results(sample_frame):
    X = sample_frame["comment"]
    y = sample_frame["label"].map({"Neutral": 0, "Offensive": 1})
    candidates = build_candidate_models()
    name, estimator, results = select_model(candidates, X, y, max_splits=3)
    assert name in candidates
    assert estimator is candidates[name]
    assert list(results.columns) == ["model", "cv_f1_macro_mean", "cv_f1_macro_std", "cv_folds"]
    assert results["cv_f1_macro_mean"].between(0, 1).all()
