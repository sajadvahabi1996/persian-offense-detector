"""Load trained artifacts and classify new Persian comments."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib

from .text import PersianNormalizer

LABEL_NAMES = {0: "Neutral", 1: "Offensive"}


def load_model(path: str | Path) -> dict[str, Any]:
    artifact_path = Path(path).expanduser()
    if not artifact_path.is_file():
        raise FileNotFoundError(f"Model artifact not found: {artifact_path}")
    artifact = joblib.load(artifact_path)
    if not isinstance(artifact, dict) or "model" not in artifact:
        raise ValueError("Invalid model artifact: expected a package artifact containing 'model'.")
    return artifact


def predict_comments(model_or_artifact: Any, comments: str | list[str]) -> list[dict[str, Any]]:
    """Return labels and offensive probabilities for one or more comments."""
    model = model_or_artifact.get("model") if isinstance(model_or_artifact, dict) else model_or_artifact
    if model is None or not hasattr(model, "predict_proba"):
        raise ValueError("A fitted classifier with predict_proba() is required.")

    items = [comments] if isinstance(comments, str) else list(comments)
    normalized = [PersianNormalizer.normalize(comment) for comment in items]
    if any(not text for text in normalized):
        raise ValueError("Comments must not be empty after normalization.")

    labels = model.predict(normalized)
    probabilities = model.predict_proba(normalized)[:, 1]
    return [
        {
            "text": text,
            "label": LABEL_NAMES[int(label)],
            "offensive_probability": float(probability),
        }
        for text, label, probability in zip(normalized, labels, probabilities, strict=True)
    ]
