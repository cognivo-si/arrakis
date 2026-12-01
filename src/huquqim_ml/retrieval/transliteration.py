"""Uzbek Cyrillic aliases for search over the retained Uzbek Latin corpus."""

from unicodedata import normalize

# BGN/PCGN Uzbek correspondences, with ASCII apostrophes for BM25 tokens.
# https://assets.publishing.service.gov.uk/media/636cda6dd3bf7f16466f478f/TABLE_OF_CORRESPONDENCES_FOR_UZBEK_2022_final.pdf
_LETTERS = str.maketrans(
    {
        "а": "a",
        "б": "b",
        "в": "v",
        "г": "g",
        "д": "d",
        "ё": "yo",
        "ж": "j",
        "з": "z",
        "и": "i",
        "й": "y",
        "к": "k",
        "л": "l",
        "м": "m",
        "н": "n",
        "о": "o",
        "п": "p",
        "р": "r",
        "с": "s",
        "т": "t",
        "у": "u",
        "ф": "f",
        "х": "x",
        "ц": "ts",
        "ч": "ch",
        "ш": "sh",
        "ъ": "'",
        "ь": "'",
        "э": "e",
        "ю": "yu",
        "я": "ya",
        "ў": "o'",
        "қ": "q",
        "ғ": "g'",
        "ҳ": "h",
    }
)
_YE_PREDECESSORS = frozenset("аеёиоуэюяўйъь")
_UZBEK_MARKERS = frozenset("ўқғҳ")


def use_uzbek_transliteration(text: str, input_locale: str | None = None) -> bool:
    """Select transliteration when the input label or script provides evidence."""
    if input_locale == "uz_cyrl":
        return True
    return input_locale in (None, "uz_latn") and not _UZBEK_MARKERS.isdisjoint(
        normalize("NFC", text).casefold()
    )


def transliterate_uzbek_cyrillic(text: str) -> str:
    """Convert normalized, lowercase Uzbek search text, keeping other characters."""
    result = []
    previous = " "
    for char in text:
        if char == "е":
            result.append("ye" if previous in _YE_PREDECESSORS or not previous.isalpha() else "e")
        else:
            result.append(char.translate(_LETTERS))
        previous = char
    return "".join(result)
