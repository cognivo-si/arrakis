"""Text normalization for search copies. Canonical source text is never normalized."""

import unicodedata

# Uzbek Latin writes oʻ/gʻ and the tutuq belgisi with several characters.
APOSTROPHES = str.maketrans({character: "'" for character in "‘’ʻʼ`"})


def search_copy(text: str) -> str:
    """Return a lowercase, apostrophe- and whitespace-normalized copy for search."""
    normalized = unicodedata.normalize("NFC", text).translate(APOSTROPHES).casefold()
    return " ".join(normalized.split())
