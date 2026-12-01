"""Conservative input language and script detection for Uzbek and Russian."""

import re
from typing import Literal, TypedDict
from unicodedata import name

from huquqim_ml.common.text import search_copy

type Language = Literal["uz", "ru", "und"]
type Script = Literal["Latn", "Cyrl", "mixed", "none"]


class InputLanguage(TypedDict):
    language: Language
    script: Script
    uncertain: bool


UZBEK_CYRILLIC_MARKERS = frozenset("ўқғҳ")
_WORD = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)*")
_UZBEK_LATIN_WORDS = frozenset(
    "adashdim bilmayman do'kon do'kondan ham hozir ikki ishlamay keyin oldim oylik "
    "qachon qoldi qolganini to'lashdi yarmini".split()
)
_UZBEK_CYRILLIC_WORDS = frozenset(
    "адашдим билмайман дўкон дўкондан ҳозир икки ишламай кейин олдим ойлик "
    "қачон қолди қолганини тўлашди ҳам ярмини".split()
)
_UZBEK_LATIN_ENDINGS = ("ning", "ni", "dan", "gan", "di", "dim", "lar")
_UZBEK_CYRILLIC_ENDINGS = ("нинг", "ни", "дан", "ган", "ди", "дим", "лар")
_RUSSIAN_WORDS = frozenset(
    "выплатили зарплата зарплату зарплаты магазине купил купила ошибся ошиблась "
    "остальное перестал работать только через".split()
)
_RUSSIAN_FUNCTION_WORDS = frozenset(
    "а в во вы для до за и из к как мне мы на не но о он она по с что я".split()
)
_RUSSIAN_ENDINGS = ("ого", "ему", "ыми", "ами", "ешь", "ется", "ются", "лась", "лись")


def _script(text: str) -> Script:
    scripts = {name(char, "").partition(" ")[0] for char in set(text) if char.isalpha()}
    if {"LATIN", "CYRILLIC"} <= scripts:
        return "mixed"
    if "LATIN" in scripts:
        return "Latn"
    if "CYRILLIC" in scripts:
        return "Cyrl"
    return "none"


def _word_evidence(words: set[str], lexicon: frozenset[str], endings: tuple[str, ...]) -> int:
    # A known word is stronger evidence than a suffix, which can occur by chance.
    return 2 * len(words & lexicon) + sum(
        len(word) >= 5 and word.endswith(endings) for word in words - lexicon
    )


def detect_input_language(text: str) -> InputLanguage:
    """Infer the language of a turn from its script, words, and endings."""
    normalized = search_copy(text)
    script = _script(normalized)
    if script in ("none", "mixed"):
        return InputLanguage(language="und", script=script, uncertain=True)

    words = set(_WORD.findall(normalized))
    language: Language = "und"
    if script == "Latn":
        if _word_evidence(words, _UZBEK_LATIN_WORDS, _UZBEK_LATIN_ENDINGS) >= 2:
            language = "uz"
    else:
        uzbek_marker = not UZBEK_CYRILLIC_MARKERS.isdisjoint(normalized)
        russian_marker = "ы" in normalized
        uzbek = _word_evidence(words, _UZBEK_CYRILLIC_WORDS, _UZBEK_CYRILLIC_ENDINGS)
        russian = _word_evidence(words, _RUSSIAN_WORDS, _RUSSIAN_ENDINGS)
        uzbek += 3 * uzbek_marker
        russian += 3 * russian_marker + len(words & _RUSSIAN_FUNCTION_WORDS)
        if not (uzbek_marker and russian_marker):
            if uzbek >= russian + 2:
                language = "uz"
            elif russian >= uzbek + 2:
                language = "ru"

    return InputLanguage(language=language, script=script, uncertain=language == "und")
