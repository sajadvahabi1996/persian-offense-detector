from __future__ import annotations

import pandas as pd
import pytest


@pytest.fixture
def sample_frame() -> pd.DataFrame:
    rows = []
    for index in range(36):
        rows.append(
            {
                "comment": f"این محصول بسیار خوب و مناسب است شماره {index}",
                "label": "Neutral",
            }
        )
        rows.append(
            {
                "comment": f"این نظر نامناسب و آزاردهنده است شماره {index}",
                "label": "Offensive",
            }
        )
    return pd.DataFrame(rows)
