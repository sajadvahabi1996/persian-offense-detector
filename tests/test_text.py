from persian_offense_detector.text import (
    FEATURE_COLUMNS,
    PersianFeatureTransformer,
    PersianNormalizer,
    persian_features,
)


def test_normalizer_unifies_arabic_characters_and_whitespace():
    assert PersianNormalizer.normalize("  كِتاب  يي  ") == "کتاب یی"


def test_normalizer_handles_missing_values():
    assert PersianNormalizer.normalize(None) == ""


def test_normalizer_reduces_repeated_punctuation():
    assert PersianNormalizer.normalize("سلام!!!!") == "سلام!"


def test_feature_extraction_is_finite_and_complete():
    features = persian_features("سلام دنیا ۱۲۳!")
    assert set(FEATURE_COLUMNS).issubset(features)
    assert all(value >= 0 for value in features.values())


def test_feature_transformer_returns_sparse_matrix():
    transformer = PersianFeatureTransformer()
    matrix = transformer.fit_transform(["سلام", "این یک متن طولانی تر است!!!", "123 متن؟"])
    assert matrix.shape == (3, len(FEATURE_COLUMNS))
    assert matrix.nnz > 0
