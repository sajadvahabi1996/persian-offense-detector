"""Dataset loading and validation for Persian offensive-comment data."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .text import PersianNormalizer

LABEL_MAP = {
    "neutral": 0,
    "offensive": 1,
    "0": 0,
    "0.0": 0,
    "1": 1,
    "1.0": 1,
}


class DatasetValidationError(ValueError):
    """Raised when an input dataset does not satisfy the documented schema."""


def load_dataset(
    path: str | Path,
    *,
    text_column: str = "comment",
    label_column: str = "label",
) -> pd.DataFrame:
    """Load an Excel dataset and return normalized text with binary labels.

    Expected columns are ``comment`` and ``label``. Labels may be Neutral /
    Offensive (case-insensitive) or their numeric equivalents 0 / 1.
    Rows missing either field are discarded; unknown labels are rejected.
    """
    dataset_path = Path(path).expanduser()
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {dataset_path}")

    try:
        frame = pd.read_excel(dataset_path)
    except Exception as exc:  # pandas/openpyxl provide several IO exceptions
        raise DatasetValidationError(f"Could not read Excel dataset: {exc}") from exc

    missing_columns = {text_column, label_column}.difference(frame.columns)
    if missing_columns:
        expected = ", ".join(sorted(missing_columns))
        raise DatasetValidationError(f"Missing required column(s): {expected}")

    frame = frame[[text_column, label_column]].copy()
    frame = frame.dropna(subset=[text_column, label_column])
    frame[text_column] = frame[text_column].map(PersianNormalizer.normalize)
    frame = frame.loc[frame[text_column].str.len() > 0].copy()

    raw_labels = frame[label_column].map(lambda value: str(value).strip().casefold())
    mapped = raw_labels.map(LABEL_MAP)
    unknown = sorted(raw_labels.loc[mapped.isna()].unique().tolist())
    if unknown:
        preview = ", ".join(repr(value) for value in unknown[:8])
        raise DatasetValidationError(
            "Unsupported label value(s): "
            f"{preview}. Use Neutral/Offensive or 0/1."
        )

    result = pd.DataFrame(
        {
            "comment_clean": frame[text_column].astype(str),
            "y": mapped.astype("int64"),
        }
    ).reset_index(drop=True)

    if result.empty:
        raise DatasetValidationError("No usable rows remain after removing missing/empty values.")
    if result["y"].nunique() != 2:
        raise DatasetValidationError("The dataset must contain both Neutral and Offensive labels.")

    return result
