from __future__ import annotations

import pandas as pd
import pytest

from persian_offense_detector.data import DatasetValidationError, load_dataset


def test_load_dataset_normalizes_and_maps_labels(tmp_path):
    path = tmp_path / "dataset.xlsx"
    pd.DataFrame(
        {
            "comment": ["كِتاب خوب", "متن بد"],
            "label": ["Neutral", "Offensive"],
        }
    ).to_excel(path, index=False)

    frame = load_dataset(path)
    assert frame["comment_clean"].tolist() == ["کتاب خوب", "متن بد"]
    assert frame["y"].tolist() == [0, 1]


def test_load_dataset_rejects_unknown_labels(tmp_path):
    path = tmp_path / "dataset.xlsx"
    pd.DataFrame({"comment": ["متن یک", "متن دو"], "label": ["Neutral", "Other"]}).to_excel(
        path, index=False
    )
    with pytest.raises(DatasetValidationError, match="Unsupported label"):
        load_dataset(path)


def test_load_dataset_requires_expected_columns(tmp_path):
    path = tmp_path / "dataset.xlsx"
    pd.DataFrame({"text": ["متن"], "category": ["Neutral"]}).to_excel(path, index=False)
    with pytest.raises(DatasetValidationError, match="Missing required"):
        load_dataset(path)


def test_load_dataset_rejects_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path / "missing.xlsx")
