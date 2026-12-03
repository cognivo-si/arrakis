"""Text normalization for search copies. Canonical source text is never normalized."""

import re
import unicodedata

# Uzbek Latin writes oʻ/gʻ and the tutuq belgisi with several characters.
APOSTROPHES = str.maketrans({character: "'" for character in "‘’ʻʼ`"})


def search_copy(text: str) -> str:
    """Return a lowercase, apostrophe- and whitespace-normalized copy for search."""
    normalized = unicodedata.normalize("NFC", text).translate(APOSTROPHES).casefold()
    return " ".join(normalized.split())


def excerpt(text: str, focus: str, limit: int) -> str:
    """The contiguous slice of ``text`` (at most ``limit`` characters, cut at line or
    sentence ends) that shares the most words with ``focus``; the earliest on ties."""
    bounds = _segments(text, limit)
    words = {word for word in re.findall(r"\w{3,}", search_copy(focus))}
    best: tuple[int, int, int, int] | None = None  # (overlap, hits, -start, end)
    for i, (start, _) in enumerate(bounds):
        end = start
        for _, segment_end in bounds[i:]:
            if segment_end - start > limit:
                break
            end = segment_end
        window = re.findall(r"\w{3,}", search_copy(text[start:end]))
        overlap = len(words & set(window))
        hits = sum(word in words for word in window)
        candidate = (overlap, hits, -start, end)
        if best is None or candidate[:3] > best[:3]:
            best = candidate
    assert best is not None
    return text[-best[2] : best[3]].strip()


def _segments(text: str, limit: int) -> list[tuple[int, int]]:
    """Line spans; a line longer than ``limit`` is cut at sentence ends, then at spaces."""
    spans: list[tuple[int, int]] = []
    for line in re.finditer(r"[^\n]+\n*", text):
        start, end = line.span()
        while end - start > limit:
            piece = text[start : start + limit]
            cut = max(piece.rfind(". "), piece.rfind("; "))
            cut = cut + 2 if cut > 0 else (piece.rfind(" ") + 1 or limit)
            spans.append((start, start + cut))
            start += cut
        spans.append((start, end))
    return spans
