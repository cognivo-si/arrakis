import pytest

from huquqim_ml.common.text import search_copy


@pytest.mark.parametrize("okina", ["ʻ", "‘", "’", "ʼ", "`", "'"])
def test_apostrophe_variants_share_one_search_form(okina: str) -> None:
    assert search_copy(f"To{okina}lov") == "to'lov"


def test_collapses_whitespace_and_lowercases() -> None:
    assert search_copy("  Mehnat\n\tHAQI  ") == "mehnat haqi"


def test_composes_unicode_before_comparing() -> None:
    decomposed = "Yól"  # o + combining acute accent
    assert search_copy(decomposed) == search_copy("Yól") == "yól"
