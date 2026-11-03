"""Holdout evaluation and optional diagnostic visualizations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate_classifier(model: Any, X_test: Any, y_test: Any) -> dict[str, Any]:
    """Evaluate a fitted binary classifier once on the untouched holdout set."""
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]
    return {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "f1_macro": float(f1_score(y_test, predictions, average="macro", zero_division=0)),
        "precision_offensive": float(precision_score(y_test, predictions, zero_division=0)),
        "recall_offensive": float(recall_score(y_test, predictions, zero_division=0)),
        "f1_offensive": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "average_precision": float(average_precision_score(y_test, probabilities)),
        "brier_score": float(brier_score_loss(y_test, probabilities)),
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=[0, 1]).tolist(),
        "classification_report": classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["Neutral", "Offensive"],
            output_dict=True,
            zero_division=0,
        ),
    }


def write_metrics(metrics: dict[str, Any], path: str | Path) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def create_diagnostic_plots(
    y_true: Any,
    y_probability: np.ndarray,
    output_dir: str | Path,
) -> list[Path]:
    """Write confusion-matrix, ROC, PR, and calibration plots.

    Matplotlib is intentionally an optional dependency. The core training and
    inference workflow does not depend on plotting libraries.
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.calibration import calibration_curve
        from sklearn.metrics import ConfusionMatrixDisplay, precision_recall_curve, roc_curve
    except ImportError as exc:
        raise RuntimeError(
            "Plotting requires the optional dependencies in requirements-viz.txt."
        ) from exc

    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    predictions = (y_probability >= 0.5).astype(int)
    created: list[Path] = []

    fig, axis = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_true,
        predictions,
        labels=[0, 1],
        display_labels=["Neutral", "Offensive"],
        cmap="Blues",
        ax=axis,
        colorbar=False,
    )
    axis.set_title("Confusion Matrix")
    fig.tight_layout()
    target = directory / "confusion_matrix.png"
    fig.savefig(target, dpi=160)
    plt.close(fig)
    created.append(target)

    fpr, tpr, _ = roc_curve(y_true, y_probability)
    fig, axis = plt.subplots(figsize=(5, 4))
    axis.plot(fpr, tpr, label=f"AUC = {roc_auc_score(y_true, y_probability):.3f}")
    axis.plot([0, 1], [0, 1], "k--", linewidth=1)
    axis.set(xlabel="False Positive Rate", ylabel="True Positive Rate", title="ROC Curve")
    axis.legend()
    fig.tight_layout()
    target = directory / "roc_curve.png"
    fig.savefig(target, dpi=160)
    plt.close(fig)
    created.append(target)

    precision, recall, _ = precision_recall_curve(y_true, y_probability)
    fig, axis = plt.subplots(figsize=(5, 4))
    axis.plot(recall, precision, label=f"AP = {average_precision_score(y_true, y_probability):.3f}")
    axis.set(xlabel="Recall", ylabel="Precision", title="Precision-Recall Curve")
    axis.legend()
    fig.tight_layout()
    target = directory / "precision_recall_curve.png"
    fig.savefig(target, dpi=160)
    plt.close(fig)
    created.append(target)

    true_fraction, predicted_fraction = calibration_curve(
        y_true, y_probability, n_bins=10, strategy="uniform"
    )
    fig, axis = plt.subplots(figsize=(5, 4))
    axis.plot(predicted_fraction, true_fraction, "s-", label="Model")
    axis.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    axis.set(xlabel="Mean Predicted Probability", ylabel="Fraction of Positives", title="Calibration")
    axis.legend()
    fig.tight_layout()
    target = directory / "calibration_curve.png"
    fig.savefig(target, dpi=160)
    plt.close(fig)
    created.append(target)

    return created
