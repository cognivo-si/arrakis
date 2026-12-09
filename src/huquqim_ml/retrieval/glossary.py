"""Query expansion: add legal terms for everyday words before searching.

People write "maosh" or "зарплата"; the law says "ish haqi". BM25 cannot bridge that
gap, and dense search does so only partly. When a trigger occurs in the question, its
legal terms are appended to the search text (the question itself is kept). Russian
triggers add Uzbek terms, so Russian questions can reach the Uzbek law text.

This is a draft written without the lawyer (``GLOSSARY_VERSION`` says so); entries are
general everyday-to-legal mappings, not copied from evaluation questions. Opt-in until
measured; replace with the lawyer's list when it arrives.
"""

import re

from huquqim_ml.common.text import search_copy

GLOSSARY_VERSION = "glossary-v1-draft"

# (triggers matched at a word start after search folding, legal terms appended)
GLOSSARY: tuple[tuple[tuple[str, ...], str], ...] = (
    # wages and work
    (("maosh", "oylik", "oylig", "zarplata", "зарплат", "заработ", "оклад"), "ish haqi to'lash"),
    (
        ("bo'shat", "haydad", "haydash", "ishdan chiqar", "увол", "сократ"),
        "mehnat shartnomasini bekor qilish ishdan bo'shatish",
    ),
    (("ushlab qol", "удерж", "вычет"), "ish haqidan ushlab qolish"),
    (("hisob-kitob", "расчет", "расчёт"), "mehnat shartnomasi bekor qilinganda hisob-kitob"),
    (("otpusk", "отпуск"), "mehnat ta'tili"),
    (("shtat", "сокращени"), "xodimlar sonini qisqartirish"),
    # purchases and consumers
    (
        ("buzil", "nosoz", "sifatsiz", "brak", "сломал", "брак", "неисправ"),
        "sifatsiz tovar iste'molchining huquqlari",
    ),
    (
        ("qaytar", "almashtir", "вернуть", "верните", "вернул", "возврат", "обмен"),
        "tovarni qaytarish almashtirish iste'molchi",
    ),
    (("do'kon", "magazin", "магазин", "продав"), "sotuvchi"),
    (("garantiya", "гарант"), "kafolat muddati"),
    (("yetkazib", "kelmadi", "доставк", "не привез"), "tovarni topshirish muddati"),
    (("oldindan to'la", "oldindan pul", "предоплат", "аванс"), "oldindan to'lov"),
    # housing
    (
        ("ijara", "kvartira", "uy egasi", "аренд", "квартир", "хозяин"),
        "turar joy ijarasi ijaraga beruvchi",
    ),
    # family
    (("aliment", "алимент"), "aliment voyaga yetmagan bolalarni ta'minlash"),
    (("ajrash", "развод", "развел", "развёл", "развед"), "nikohdan ajratish"),
    # administrative and migration
    (("jarima", "штраф"), "ma'muriy javobgarlik jarima"),
    (("tezlik", "скорост"), "transport vositasini boshqarish tezlik"),
    (
        ("propiska", "ro'yxatdan", "регистрац", "прописк"),
        "vaqtincha ro'yxatga olish chet el fuqarosi",
    ),
    (("chet el fuqaro", "иностран", "гражданин казах", "гражданин росс"), "chet el fuqarosi"),
    # crime
    (
        ("sindir", "singdir", "shikastla", "o'zganing mulk", "разбил", "повредил", "порча"),
        "o'zganing mulkini qasddan nobud qilish yoki unga zarar yetkazish",
    ),
    (("aldab", "aldadi", "firibgar", "мошенн", "обман"), "firibgarlik"),
    (
        ("o'g'irla", "o'girla", "og'irla", "ogirla", "o'g'ri", "украл", "краж"),
        "o'g'rilik talon-toroj",
    ),
)

_PATTERNS = tuple(
    (re.compile("|".join(r"(?<!\w)" + re.escape(search_copy(t)) for t in triggers)), terms)
    for triggers, terms in GLOSSARY
)


def expand_query(text: str) -> str:
    """``text`` plus the legal terms of every matching entry, each added once."""
    folded = search_copy(text)
    added = [terms for pattern, terms in _PATTERNS if pattern.search(folded)]
    return f"{text}\n{' '.join(dict.fromkeys(added))}" if added else text
