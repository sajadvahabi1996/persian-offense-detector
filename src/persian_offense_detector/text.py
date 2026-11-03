"""Persian text normalization and lightweight linguistic features."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler


_REPLACEMENTS = str.maketrans(
    {
        "ك": "ک",
        "ي": "ی",
        "ى": "ی",
        "ئ": "ی",
        "ة": "ه",
        "ؤ": "و",
        "ٱ": "ا",
        "أ": "ا",
        "إ": "ا",
        "آ": "آ",
        "﷼": "ریال",
        "ـ": "",
    }
)
_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670]")
_WHITESPACE_RE = re.compile(r"\s+")
_REPEATED_PUNCTUATION_RE = re.compile(r"([.!?؟،])\1+")


class PersianNormalizer:
    """Normalize common Arabic/Persian character variants consistently."""

    @staticmethod
    def normalize(text: object) -> str:
        if text is None:
            return ""
        if not isinstance(text, str):
            # Missing scalar values such as NaN should not become the literal
            # token "nan" during inference or preprocessing.
            try:
                if bool(np.isnan(text)):
                    return ""
            except (TypeError, ValueError):
                pass
            text = str(text)

        normalized = unicodedata.normalize("NFKC", text).translate(_REPLACEMENTS)
        normalized = _DIACRITICS_RE.sub("", normalized)
        normalized = normalized.replace("\u200c", " ")
        normalized = _WHITESPACE_RE.sub(" ", normalized).strip()
        normalized = _REPEATED_PUNCTUATION_RE.sub(r"\1", normalized)
        return normalized


def persian_features(text: str) -> dict[str, float]:
    """Return deterministic, language-agnostic and Persian-aware features."""
    text = PersianNormalizer.normalize(text)
    char_count = len(text)
    words = text.split()
    word_count = len(words)
    persian_chars = sum("\u0600" <= char <= "\u06ff" for char in text)

    return {
        "len_chars": float(char_count),
        "len_words": float(word_count),
        "avg_word_len": float(char_count / max(word_count, 1)),
        "exclamation": float(text.count("!")),
        "question": float(text.count("؟") + text.count("?")),
        "persian_ratio": float(persian_chars / max(char_count, 1)),
        "digit_ratio": float(sum(char.isdigit() for char in text) / max(char_count, 1)),
        "repeat_ratio": float(
            sum(text[index] == text[index - 1] for index in range(1, char_count))
            / max(char_count, 1)
        ),
    }


FEATURE_COLUMNS = (
    "len_chars",
    "len_words",
    "avg_word_len",
    "exclamation",
    "question",
    "persian_ratio",
    "digit_ratio",
    "repeat_ratio",
)


class PersianFeatureTransformer(BaseEstimator, TransformerMixin):
    """Convert raw text into scaled numeric Persian/text-style features.

    The transformer is compatible with scikit-learn pipelines, so the scaler
    is fitted only on each training fold and cannot leak holdout information.
    """

    def __init__(self, feature_columns: tuple[str, ...] = FEATURE_COLUMNS):
        self.feature_columns = feature_columns

    def _to_array(self, texts: Iterable[object]) -> np.ndarray:
        rows = [persian_features(PersianNormalizer.normalize(text)) for text in texts]
        if not rows:
            return np.empty((0, len(self.feature_columns)), dtype=float)
        return np.asarray(
            [[row[column] for column in self.feature_columns] for row in rows],
            dtype=float,
        )

    def fit(self, X: Iterable[object], y: object = None) -> "PersianFeatureTransformer":
        values = self._to_array(X)
        self.scaler_ = StandardScaler()
        self.scaler_.fit(values)
        self.n_features_in_ = values.shape[1]
        return self

    def transform(self, X: Iterable[object]) -> csr_matrix:
        if not hasattr(self, "scaler_"):
            raise RuntimeError("PersianFeatureTransformer must be fitted before transform().")
        values = self._to_array(X)
        return csr_matrix(self.scaler_.transform(values))

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        return np.asarray(self.feature_columns, dtype=object)
