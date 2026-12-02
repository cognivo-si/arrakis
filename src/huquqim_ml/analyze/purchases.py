"""Purchase-item facts for turn analysis: defect, days after purchase and seller type.

Patterns run on the turn after one-code-point apostrophes are unified, so offsets
stay valid for the raw text. Unclear statements produce no fact: a month ("bir oydan
keyin") has no fixed number of days, and a marketplace seller may be a business or a
private person, so both are left for Go to ask about.
"""

import re
from typing import Literal, TypedDict

type PurchaseField = Literal["defect_reported", "days_after_purchase", "seller_type"]
type PurchaseValue = int | Literal["yes", "no", "business", "private", "unknown"]


class PurchaseEvidence(TypedDict):
    field: PurchaseField
    value: PurchaseValue
    start: int
    end: int


def _words(*alternatives: str) -> re.Pattern[str]:
    return re.compile(r"\b(?:" + "|".join(alternatives) + r")\b", re.IGNORECASE)


_NUMBERS = {
    "bir": 1, "ikki": 2, "uch": 3, "to'rt": 4, "besh": 5, "olti": 6, "yetti": 7,
    "sakkiz": 8, "to'qqiz": 9, "o'n": 10, "yigirma": 20, "o'ttiz": 30,
    "бир": 1, "икки": 2, "уч": 3, "тўрт": 4, "беш": 5, "олти": 6, "етти": 7,
    "саккиз": 8, "тўққиз": 9, "ўн": 10, "йигирма": 20, "ўттиз": 30,
    "один": 1, "одну": 1, "два": 2, "две": 2, "три": 3, "четыре": 4, "пять": 5,
    "шесть": 6, "семь": 7, "восемь": 8, "девять": 9, "десять": 10,
    "двадцать": 20, "тридцать": 30,
}  # fmt: skip
_TENS = r"o'n|yigirma|o'ttiz|ўн|йигирма|ўттиз|двадцать|тридцать"
_UNITS = "|".join(sorted((word for word, n in _NUMBERS.items() if n < 10), key=len, reverse=True))
_NUMBER = rf"(?:\d{{1,4}}|(?:{_TENS})(?:\s+(?:{_UNITS}))?|{_UNITS})"

_DAY = r"kun|кун|день|дня|дней"
_WEEK = r"hafta|ҳафта|неделю|недели|недель"
_DAYS_UZ = _words(
    rf"(?P<n>{_NUMBER})\s+(?P<unit>kun|hafta)(?:dan\s+(?:keyin|so'ng)|\s+o'tib|da)",
    rf"(?P<n2>{_NUMBER})\s+(?P<unit2>кун|ҳафта)(?:дан\s+(?:кейин|сўнг)|\s+ўтиб|да)",
)
_DAYS_RU = _words(
    rf"через\s+(?:(?P<n>{_NUMBER})\s+)?(?P<unit>{_DAY}|{_WEEK})",
    rf"(?P<n2>{_NUMBER})\s+(?P<unit2>{_DAY}|{_WEEK})\s+спустя",
)
_SHORT_DAYS = re.compile(
    rf"(?:через\s+)?(?P<n>{_NUMBER})(?:\s+(?P<unit>{_DAY}|{_WEEK}|hafta|ҳафта)\w*"
    r"(?:\s+(?:keyin|so'ng|o'tib|кейин|сўнг|ўтиб|спустя))?)?",
    re.IGNORECASE,
)

_DEFECT = _words(
    r"ishlamay\s+qoldi|ishlama(?:yapti|di)|buzil\w*|nosoz\w*|nuqson\w*|yoqilma\w*",
    r"ишламай\s+қолди|ишлама(?:япти|ди)|бузил\w*|носоз\w*|нуқсон\w*|ёқилма\w*",
    r"сломал\w*|перестал\w*\s+работать|не\s+работает|не\s+включается|брак\w*|дефект\w*",
    r"неисправ\w*",
)
# "Buzilmadi" reports that nothing broke; "nuqsoni yo'q" that there is no defect.
_NEGATED_BREAK = re.compile(r"(?:buzil|бузил)(?:ma|ма)", re.IGNORECASE)
_ABSENT = re.compile(r"\s+(?:yo'q|йўқ)\b", re.IGNORECASE)
_RUSSIAN_NEGATION = re.compile(r"\bне\s+\Z", re.IGNORECASE)
# "Buzilsa" and "ishlamasa" describe what might happen, not a reported defect.
_CONDITIONAL = re.compile(r"(?:sa|са)\Z", re.IGNORECASE)

_SELLER: dict[Literal["business", "private"], re.Pattern[str]] = {
    "business": _words(
        r"do'kon\w*|magazin\w*|supermarket\w*|savdo\s+markaz\w*|rasmiy\s+diler\w*",
        r"дўкон\w*|савдо\s+марказ\w*|расмий\s+дилер\w*",
        r"(?:в|из)\s+магазин\w*|магазин\w*|супермаркет\w*|у\s+официальн\w+\s+дилер\w*",
    ),
    "private": _words(
        r"(?:bir\s+)?(?:tanish|o'rtoq|do'st|qo'shni)\w*dan|bir\s+odamdan",
        r"(?:бир\s+)?(?:таниш|ўртоқ|дўст|қўшни)\w*дан|бир\s+одамдан",
        r"у\s+(?:знаком|друг|сосед)\w*|с\s+рук|у\s+частн\w+\s+лиц\w*",
    ),
}
_YES = _words(r"ha|ҳа|да")
_NO = _words(r"yo'q|йўқ|нет")

PURCHASE_CUE = _words(
    r"sotib\s+ol\w*|telefon(?:ni)?\s+oldim",
    r"сотиб\s+ол\w*|телефон(?:ни)?\s+олдим",
    r"купил[аи]?|покупк\w*",
    r"do'kondan(?:\s+[\w'-]+){0,5}\s+ol(?:dim|dik|gandim|ganman)",
    # A shop as the other side of a dispute: it ignores a complaint or keeps the money.
    # "Do'konim" (my shop) is an owner, not a customer.
    r"(?:do'kon|magazin)(?!im)\w*\b[^.!?\n]{0,40}\b(?:shikoyat\w*|pul\w*\s+qaytarma\w*)",
    r"(?:дўкон|магазин)(?!им)\w*\b[^.!?\n]{0,40}\b(?:шикоят\w*|пул\w*\s+қайтарма\w*)",
    r"магазин\w*\b[^.!?\n]{0,40}\b(?:жалоб\w*|не\s+возвращ\w*\s+деньг\w*)",
    r"дўкондан(?:\s+[\w'-]+){0,5}\s+ол(?:дим|дик|гандим|ганман)",
    r"(?<!\bbo'lib\s)sotuvchi(?!\s+bo'lib|man\b|miz\b)(?:lar)?(?:ga|dan|ning|ni|si)?",
    r"(?<!\bбўлиб\s)сотувчи(?!\s+бўлиб|ман\b|миз\b)(?:лар)?(?:га|дан|нинг|ни|си)?",
    r"продавц(?:у|ам)|(?:у|от)\s+продавц(?:а|ов)",
    r"(?<!\bработаю\s)(?<!\bработал\s)(?<!\bработала\s)продавец",
    r"kafolat\w*\s+(?:muddat\w*|tug\w*|bo'yicha|bormi)",
    r"кафолат\w*\s+(?:муддат\w*|туг\w*|бўйича|борми)",
    r"гарантийн\w*\s+срок\w*|по\s+гарантии|гаранти\w*\s+(?:истек\w*|законч\w*|действу\w*)",
    # A return or exchange needs a product or another concrete purchase cue nearby.
    r"(?:tovar\w*|mahsulot\w*|chek\s+bor|o'lcham\w*\s+to'g'ri\s+kelma\w*)"
    r"\b[^\n]{0,60}\b(?:qaytar\w*|almashtir\w*)",
    r"(?:товар\w*|маҳсулот\w*|чек\s+бор|ўлчам\w*\s+тўғри\s+келма\w*)"
    r"\b[^\n]{0,60}\b(?:қайтар\w*|алмаштир\w*)",
    r"(?:верну\w*|возврат\w*|обмен\w*|замен\w*)\s+(?:бракованн\w*\s+)?(?:товар\w*|издели\w*)",
    r"(?:товар\w*|издели\w*)\b[^.!?;\n]{0,40}\b(?:верну\w*|обмен\w*|замен\w*)",
    r"ta'mirga\s+bergan\w*|buyurtma\s+qil\w*\b[^\n]{0,90}\byetkazib\s+ber\w*",
    r"таъмирга\s+берган\w*|буюртма\s+қил\w*\b[^\n]{0,90}\bетказиб\s+бер\w*",
    r"сда(?:л[аи]?|ли)\s+в\s+ремонт|заказ\w*\b[^.!?;\n]{0,45}\b(?:достав\w*|привез\w*)",
)
# A second item needs a purchase verb: "boshqa modelga almashtirish" is about the same item.
NEW_ITEM = _words(
    r"(?:yana\s+(?:bitta|bir)|boshqa)\s+\w+(?:\s+ham)?\s+(?:sotib\s+)?oldim",
    r"\w+\s+ham\s+(?:sotib\s+)?oldim",
    r"(?:яна\s+(?:битта|бир)|бошқа)\s+\w+(?:\s+ҳам)?\s+(?:сотиб\s+)?олдим",
    r"\w+\s+ҳам\s+(?:сотиб\s+)?олдим",
    r"ещ[её]\s+(?:один|одну|одно)\s+\w+|купил[аи]?\s+ещ[её]|ещ[её]\s+купил[аи]?",
)


def _number(text: str) -> int:
    if text.isdigit():
        return int(text)
    return sum(_NUMBERS[word] for word in text.lower().split())


def _days(match: re.Match[str]) -> int:
    groups = match.groupdict()
    count = groups.get("n") or groups.get("n2")
    unit = (groups.get("unit") or groups.get("unit2") or "").lower()
    days = 1 if count is None else _number(count)
    return days * 7 if unit in ("hafta", "ҳафта", "неделю", "недели", "недель") else days


def purchase_facts(text: str, left: int, right: int) -> list[PurchaseEvidence]:
    """Return every defect, days and seller statement in ``text[left:right]``."""
    facts: list[PurchaseEvidence] = []
    for pattern in (_DAYS_UZ, _DAYS_RU):
        for match in pattern.finditer(text, left, right):
            facts.append(
                PurchaseEvidence(
                    field="days_after_purchase",
                    value=_days(match),
                    start=match.start(),
                    end=match.end(),
                )
            )
    for match in _DEFECT.finditer(text, left, right):
        word = match[0].lower()
        if (
            _NEGATED_BREAK.match(word)
            or _CONDITIONAL.search(word)
            or (word.startswith(("nuqson", "нуқсон")) and _ABSENT.match(text, match.end(), right))
            or _RUSSIAN_NEGATION.search(text, left, match.start())
        ):
            continue
        facts.append(
            PurchaseEvidence(
                field="defect_reported", value="yes", start=match.start(), end=match.end()
            )
        )
    for seller, pattern in _SELLER.items():
        for match in pattern.finditer(text, left, right):
            facts.append(
                PurchaseEvidence(
                    field="seller_type", value=seller, start=match.start(), end=match.end()
                )
            )
    return sorted(facts, key=lambda fact: fact["start"])


def short_purchase_reply(
    text: str, left: int, right: int, field: PurchaseField
) -> PurchaseEvidence | None:
    """Read a whole trimmed reply as the value of the pending purchase field."""
    span = (left, right)
    if field == "seller_type":
        for seller, pattern in _SELLER.items():
            if pattern.fullmatch(text, left, right):
                return PurchaseEvidence(field=field, value=seller, start=left, end=right)
    elif field == "defect_reported":
        if _YES.fullmatch(text, left, right) or _DEFECT.fullmatch(text, left, right):
            return PurchaseEvidence(field=field, value="yes", start=span[0], end=span[1])
        if _NO.fullmatch(text, left, right):
            return PurchaseEvidence(field=field, value="no", start=span[0], end=span[1])
    elif match := (
        _DAYS_RU.fullmatch(text, left, right)
        or _DAYS_UZ.fullmatch(text, left, right)
        or _SHORT_DAYS.fullmatch(text, left, right)
    ):
        return PurchaseEvidence(field=field, value=_days(match), start=left, end=right)
    return None
