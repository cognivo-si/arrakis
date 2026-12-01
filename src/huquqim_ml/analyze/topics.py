"""Development phrase baseline for Analyze journey and domain labels."""

import re
from collections.abc import Sequence

from huquqim_ml.common.text import search_copy


def _words(*alternatives: str) -> re.Pattern[str]:
    return re.compile(r"\b(?:" + "|".join(alternatives) + r")\b")


# Use the input text in any supported script. The requested answer locale may differ.
_CUES = {
    "purchase": _words(
        r"sotuvchiga|sotib oldim|nuqsonli tovar\w*|iste'molchi\w*",
        r"сотувчига|сотиб олдим|нуқсонли товар\w*|истеъмолчи\w*",
        r"продавцу|купил[аи]?|бракованн\w* товар\w*|прав[ао] потребител\w*",
    ),
    "wages": _words(
        r"ish haqq?i(?:ni(?:ng)?|ga|dan|m\w*|ng\w*)?|oylig\w+|maosh\w*",
        r"иш ҳаққ?и(?:ни(?:нг)?|га|дан|м\w*|нг\w*)?|ойлиг\w+|маош\w*",
        r"зарплат\w*|заработн\w+ плат\w*",
    ),
    "employment": _words(
        r"mehnat shartnoma\w*|ishdan bo'shat\w*",
        r"меҳнат шартнома\w*|ишдан бўшат\w*",
        r"трудов\w+ договор\w*|уволи\w*|увольнен\w*",
    ),
    "housing": _words(
        r"uy egasi\w*|ijarachi\w*|uy ijara\w*",
        r"уй эгаси\w*|ижарачи\w*|уй ижара\w*",
        r"арендодател\w*|наймодател\w*|аренд\w* квартир\w*|выселен\w*",
    ),
    "family": _words(
        r"aliment\w*|nikoh\w*", r"алимент\w*|никоҳ\w*", r"развод\w*|расторжен\w+ брака"
    ),
    "education": _words(r"universitet\w*|maktab\w*", r"университет\w*|мактаб\w*", r"школ[аыуе]"),
    "benefits": _words(r"nafaqa\w*", r"нафақа\w*", r"социальн\w+ выплат\w*|пособи[еяюий]\w*"),
    "administrative": _words(
        r"ma'muriy jarima\w*", r"маъмурий жарима\w*", r"административн\w+ штраф\w*"
    ),
    "business": _words(
        r"tadbirkor\w*|korxonani ro'yxatdan o'tkaz\w*",
        r"тадбиркор\w*",
        r"предпринимател\w*",
    ),
    "criminal": _words(
        r"jinoyat\w*", r"жиноят\w*", r"уголовн\w+ (?:дел\w*|кодекс\w*|ответственност\w*)"
    ),
    "migration": _words(
        r"yashash guvohnoma\w*|fuqarolikni olish",
        r"яшаш гувоҳнома\w*|фуқароликни олиш",
        r"вид на жительство|миграционн\w+ уч[её]т\w*",
    ),
}

# Inherit a topic only for an explicit follow-up. An unfamiliar new question may change it.
_FOLLOW_UP = {
    "keyin nima qilaman",
    "endi nima qilay",
    "qanday hujjatlar kerak",
    "кейин нима қиламан",
    "энди нима қилай",
    "қандай ҳужжатлар керак",
    "что делать дальше",
    "какие документы нужны",
}


def _domains(text: str) -> set[str]:
    return {domain for domain, pattern in _CUES.items() if pattern.search(text)}


def _domain(matches: set[str]) -> str:
    if "criminal" in matches:
        return "criminal"
    return next(iter(matches)) if len(matches) == 1 else "other"


def classify(question: str, history: Sequence[dict[str, str]]) -> tuple[str, str]:
    """Return (journey, domain). Earlier user text can supply only a follow-up's domain."""
    text = search_copy(question)
    domain = _domain(_domains(text))
    journey = domain if domain in {"purchase", "wages"} else "other"
    if text.rstrip("?!., ") in _FOLLOW_UP:
        previous = next((turn["text"] for turn in reversed(history) if turn["role"] == "user"), "")
        domain = _domain(_domains(search_copy(previous)))
    return journey, domain
