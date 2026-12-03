"""Internal turn analysis for wage and purchase facts and dismissal cues."""

import re
from collections.abc import Mapping
from typing import Literal, TypedDict
from unicodedata import category

from huquqim_ml.analyze.purchases import (
    NEW_ITEM,
    PURCHASE_CUE,
    PurchaseEvidence,
    PurchaseField,
    PurchaseValue,
    purchase_facts,
    short_purchase_reply,
)
from huquqim_ml.analyze.topics import classify
from huquqim_ml.common.language import InputLanguage, detect_input_language
from huquqim_ml.common.text import APOSTROPHES

type Journey = Literal["wages", "purchase", "unknown", "mixed"]
type AnswerLocale = Literal["uz_latn", "uz_cyrl", "ru"]
type WageField = Literal["payment_month", "payment_year", "payment_status"]
type Field = WageField | PurchaseField
type PaymentStatus = Literal["none", "partial", "full"]
type WageValue = int | PaymentStatus | Literal["unknown"]
type FactValue = WageValue | PurchaseValue
type ProposalKind = Literal["new", "answer_to_pending", "correction"]
_PURCHASE_FIELDS: tuple[PurchaseField, ...] = (
    "days_after_purchase",
    "defect_reported",
    "seller_type",
)


class Scope(TypedDict):
    scope_id: str
    kind: Literal["pay_period", "purchase_item"]


class PendingQuestion(TypedDict):
    question_id: str
    field: Field
    scope_id: str


class ConfirmedFact(TypedDict):
    field: Field
    value: FactValue
    scope_id: str


class TurnInput(TypedDict):
    turn_id: str
    question: str
    answer_locale: AnswerLocale
    scopes: list[Scope]
    active_scope_id: str | None
    pending_question: PendingQuestion | None
    confirmed_facts: list[ConfirmedFact]


class _Evidence(TypedDict):
    field: Field
    value: FactValue
    start: int
    end: int


class FactProposal(_Evidence):
    scope_id: str
    kind: ProposalKind


class RiskCue(TypedDict):
    code: Literal["dismissal"]
    start: int
    end: int
    scope_id: str | None


class TurnAnalysis(TypedDict):
    journey: Journey
    input_language: InputLanguage
    proposed_scopes: list[Scope]
    fact_proposals: list[FactProposal]
    risk_cues: list[RiskCue]


def _words(*alternatives: str) -> re.Pattern[str]:
    return re.compile(r"\b(?:" + "|".join(alternatives) + r")\b", re.IGNORECASE)


_WAGE_WORD = _words(
    r"oyli[kg]\w*|maosh\w*|ish\s+haqq?i\w*",
    r"ойли[кг]\w*|маош\w*|иш\s+ҳаққ?и\w*",
    r"зарплат\w*|заработн\w+\s+плат\w*",
)
_EMPLOYMENT_CUE = _words(
    r"ishla(?:yman|ymiz|ganman|ganmiz|dim|dik)|ishdan\s+bo'shat\w*",
    r"mehnat\s+shartnoma\w*|ish\s+beruvchi\w*|ta'til\w*",
    r"ишла(?:йман|ймиз|ганман|ганмиз|дим|дик)|ишдан\s+бўшат\w*",
    r"меҳнат\s+шартнома\w*|иш\s+берувчи\w*|таътил\w*",
    # A device can also have worked; require first-person or job context.
    r"я\s+(?:не\s+)?работа(?:ю|л[аи]?)|работаю\s+(?:в|на)",
    r"работа(?:ю|л[а]?)\s+продав(?:ец|цом)|продавцом\s+работаю",
    r"уволи\w*|увольн\w*",
    r"трудов\w+\s+договор\w*|работодател\w*|отпуск\w*",
)
_PURCHASE_CUE = _words(
    r"sotib\s+oldim|telefon(?:ni)?\s+oldim",
    r"сотиб\s+олдим|телефон(?:ни)?\s+олдим",
    r"купил[аи]?",
)
_PAYMENT_VERB = _words(r"to'la\w*|тўла\w*|выплат\w*|заплат\w*")
_CORRECTION = _words(
    r"adashdim|xato(?:\s+qildim)?|aslida|адашдим|хато(?:\s+қилдим)?|аслида",
    r"ошибся|ошиблась|на\s+самом\s+деле",
)
_CORRECTION_SEPARATOR = re.compile(r"[\s,:–-]*")
_UNKNOWN = _words(r"bilmayman|билмайман|не\s+знаю")
_DISMISSAL = _words(
    r"ishdan\s+(?:bo'shat|hayda|chiqar)\w*|(?:meni|bizni)\s+(?:bo'shat|hayda)\w*",
    r"qisqartirish(?:ga|da)\s+tush\w*|shtat\w*\s+qisqart\w*|ishsiz\s+qol\w*",
    r"ишдан\s+(?:бўшат|ҳайда|чиқар)\w*|(?:мени|бизни)\s+(?:бўшат|ҳайда)\w*",
    r"қисқартириш(?:га|да)\s+туш\w*|штат\w*\s+қисқарт\w*|ишсиз\s+қол\w*",
    r"уволи\w*|уволен\w*|увольня\w*|увольнени\w*|сократили|сокращени\w*",
)
# Uzbek verbs negate with -ma-: "bo'shatishmadi" reports that no dismissal happened.
_UZBEK_NEGATED_VERB = re.compile(
    r"(?:ma|ма)(?:di|dim|dik|yapti|ydi|gan|sin|ди|дим|дик|япти|йди|ган|син)\w*\Z", re.IGNORECASE
)
_CLAUSE = re.compile(r"([^.!?;,\n…]+)([.!?;,\n…]*)")

_MONTH_FORMS = (
    ("yanvar", "январ", "январь|января|январе"),
    ("fevral", "феврал", "февраль|февраля|феврале"),
    ("mart", "март", "марта|марте"),
    ("aprel", "апрел", "апрель|апреля|апреле"),
    ("may", "май", "мая|мае"),
    ("iyun", "июн", "июнь|июня|июне"),
    ("iyul", "июл", "июль|июля|июле"),
    ("avgust", "август", "августа|августе"),
    ("sentabr|sentyabr", "сентябр", "сентябрь|сентября|сентябре"),
    ("oktabr|oktyabr", "октябр", "октябрь|октября|октябре"),
    ("noyabr|noabr", "ноябр", "ноябрь|ноября|ноябре"),
    ("dekabr", "декабр", "декабрь|декабря|декабре"),
)
_MONTH_PATTERNS = tuple(
    _words(
        rf"(?:{latin})(?:ning|ni|dagi|da|dan|ga|gacha)?",
        rf"(?:{cyrillic})(?:нинг|ни|даги|да|дан|га|гача)?",
        russian,
    )
    for latin, cyrillic, russian in _MONTH_FORMS
)
_YEAR_MARKER = r"(?:\s+|[-–])(?:yil(?:i|da|gi|ning|ga)?|йил(?:и|да|ги|нинг|га)?|год(?:а|у)?)\b"
_YEAR = re.compile(rf"\b([1-9][0-9]{{3}})(?={_YEAR_MARKER})", re.IGNORECASE)
_SHORT_YEAR = re.compile(rf"([1-9][0-9]{{3}})(?:{_YEAR_MARKER})?", re.IGNORECASE)
_SHORT_MONTH = re.compile(r"0?[1-9]|1[0-2]")
_RUSSIAN_NEGATION = re.compile(r"\bне\s+\Z", re.IGNORECASE)
_REMAINDER = _words(r"qolgan\w*|қолган\w*|остат\w*|остальн\w*")
_QUALIFIED_NEGATION = re.compile(r"\s+(?:полностью|частично|только|лишь)\b", re.IGNORECASE)
_UZBEK_QUALIFIER = re.compile(r"(?:to'liq|тўлиқ|hammasini|ҳаммасини)\s+\Z", re.IGNORECASE)

_STATUS_PATTERNS: dict[PaymentStatus, re.Pattern[str]] = {
    "none": _words(
        r"to'la(?:sh|n)?(?:madi|mayapti)(?:lar)?|ber(?:ish|il)?(?:madi|mayapti)|olmadim",
        r"tush(?:madi|mayapti)|olol(?:madi[mk]?|mayapman|mayapmiz)",
        r"тўла(?:ш|н)?(?:мади|маяпти)(?:лар)?|бер(?:иш|ил)?(?:мади|маяпти)|олмадим",
        r"туш(?:мади|маяпти)|олол(?:мади[мк]?|маяпман|маяпмиз)",
        r"не\s+(?:выплатили|выплачен[аоы]?|заплатили|перечислили|получил[аи]?)",
    ),
    "partial": _words(
        r"(?:yarmini|bir\s+qismini)\s+(?:oldim|to'lashdi|berishdi)",
        r"qisman\s+(?:to'landi|to'lashdi|berildi|berishdi)|(?:yarmi|bir\s+qismi)\s+tushdi",
        r"(?:ярмини|бир\s+қисмини)\s+(?:олдим|тўлашди|беришди)",
        r"қисман\s+(?:тўланди|тўлашди|берилди|беришди)|(?:ярми|бир\s+қисми)\s+тушди",
        r"(?:выплатили|заплатили|перечислили|получил[аи]?)\s+"
        r"(?:(?:только|лишь)\s+)?(?:половину|часть|частично)",
    ),
    "full": _words(
        r"(?:qolganini|qolgan\s+qismini)(?:\s+ham)?(?:\s+(?:hozir|bugun))?\s+"
        r"(?:to'lashdi|berishdi|oldim)",
        r"to'liq\s+(?:to'landi|to'lashdi|berildi|oldim)",
        r"(?:қолганини|қолган\s+қисмини)(?:\s+ҳам)?(?:\s+(?:ҳозир|бугун))?\s+"
        r"(?:тўлашди|беришди|олдим)",
        r"тўлиқ\s+(?:тўланди|тўлашди|берилди|олдим)",
        r"(?:остальное|остаток)(?:\s+тоже)?(?:\s+уже)?\s+(?:выплатили|заплатили|перечислили)",
        r"(?:выплатили|заплатили|перечислили|получил[аи]?)\s+полностью",
    ),
}
_SHORT_STATUS: dict[PaymentStatus, re.Pattern[str]] = {
    "none": _words(r"umuman\s+yo'q|умуман\s+йўқ|совсем\s+нет"),
    "partial": _words(r"qisman|қисман|частично"),
    "full": _words(r"to'liq|тўлиқ|полностью"),
}


def _evidence(field: WageField, value: WageValue, span: tuple[int, int]) -> _Evidence:
    return _Evidence(field=field, value=value, start=span[0], end=span[1])


def _status_facts(text: str, left: int, right: int) -> list[_Evidence]:
    facts = []
    for status, pattern in _STATUS_PATTERNS.items():
        for match in pattern.finditer(text, left, right):
            if status == "none":
                # An unpaid remainder does not establish that the whole wage was unpaid.
                # "To'liq bermadi" (not paid in full) does not establish that nothing was paid.
                if (
                    _REMAINDER.search(text, left, right)
                    or _QUALIFIED_NEGATION.match(text, match.end(), right)
                    or _UZBEK_QUALIFIER.search(text, left, match.start())
                ):
                    continue
            elif _RUSSIAN_NEGATION.search(text, left, match.start()):
                continue
            facts.append(_evidence("payment_status", status, match.span()))
    return facts


def _clause_facts(text: str) -> list[list[_Evidence]]:
    clauses = []
    for clause in _CLAUSE.finditer(text):
        if "?" in clause[2]:
            continue
        left, right = clause.span(1)
        facts = _status_facts(text, left, right)
        facts.extend(
            _evidence("payment_year", int(year[1]), year.span(1))
            for year in _YEAR.finditer(text, left, right)
        )
        for month, pattern in enumerate(_MONTH_PATTERNS, 1):
            facts.extend(
                _evidence("payment_month", month, match.span())
                for match in pattern.finditer(text, left, right)
            )
        clauses.append(sorted(facts, key=lambda fact: fact["start"]))
    return clauses


def _by_month(clauses: list[list[_Evidence]]) -> dict[int | None, list[_Evidence]]:
    groups: dict[int | None, list[_Evidence]] = {}
    for clause in clauses:
        for fact in clause:
            if fact["field"] == "payment_month" and isinstance(fact["value"], int):
                groups.setdefault(fact["value"], [fact])
    if len(groups) < 2:
        return {next(iter(groups), None): [fact for clause in clauses for fact in clause]}

    for clause in clauses:
        months = {
            fact["value"]
            for fact in clause
            if fact["field"] == "payment_month" and isinstance(fact["value"], int)
        }
        if len(months) == 1:
            month = next(iter(months))
            groups[month].extend(fact for fact in clause if fact["field"] != "payment_month")
    return groups


def _reply_bounds(text: str) -> tuple[int, int]:
    """Trim spaces, emoji, final punctuation and a leading correction marker."""
    left, right = 0, len(text)
    while left < right and (text[left].isspace() or category(text[left]) == "So"):
        left += 1
    while right > left and (
        text[right - 1].isspace() or text[right - 1] in ".!…" or category(text[right - 1]) == "So"
    ):
        right -= 1
    correction = _CORRECTION.match(text, left, right)
    if correction and (separator := _CORRECTION_SEPARATOR.match(text, correction.end(), right)):
        left = separator.end()
    return left, right


def _short_reply(text: str, field: Field) -> _Evidence | PurchaseEvidence | None:
    left, right = _reply_bounds(text)
    if left == right:
        return None
    if _UNKNOWN.fullmatch(text, left, right):
        return _Evidence(field=field, value="unknown", start=left, end=right)
    if field in _PURCHASE_FIELDS:
        return short_purchase_reply(text, left, right, field)
    if field == "payment_year" and (year := _SHORT_YEAR.fullmatch(text, left, right)):
        return _evidence(field, int(year[1]), year.span(1))
    if field == "payment_month":
        if month_number := _SHORT_MONTH.fullmatch(text, left, right):
            return _evidence(field, int(month_number[0]), month_number.span())
        for month, pattern in enumerate(_MONTH_PATTERNS, 1):
            if match := pattern.fullmatch(text, left, right):
                return _evidence(field, month, match.span())
    if field == "payment_status":
        for status, pattern in _SHORT_STATUS.items():
            if match := pattern.fullmatch(text, left, right):
                return _evidence(field, status, match.span())
        for fact in _status_facts(text, left, right):
            if (fact["start"], fact["end"]) == (left, right):
                return fact
    return None


def _single_value(facts: list[_Evidence], field: WageField) -> _Evidence | None:
    matching = [fact for fact in facts if fact["field"] == field]
    return matching[0] if len({fact["value"] for fact in matching}) == 1 else None


def _compatible_scopes(
    confirmed: dict[str, dict[Field, FactValue]],
    month: int | None,
    year: int | None,
) -> list[str]:
    if month is None:
        return list(confirmed)

    checks: list[tuple[WageField, int]] = [("payment_month", month)]
    if year is not None:
        checks.append(("payment_year", year))
    candidates = [
        scope
        for scope, values in confirmed.items()
        if all(values.get(field) in (None, "unknown", value) for field, value in checks)
    ]
    for field, value in checks:
        exact = [scope for scope in candidates if confirmed[scope].get(field) == value]
        candidates = exact or candidates
    return candidates


def _dismissal_cues(text: str) -> list[RiskCue]:
    return [
        RiskCue(code="dismissal", start=match.start(), end=match.end(), scope_id=None)
        for match in _DISMISSAL.finditer(text)
        if not _RUSSIAN_NEGATION.search(text, 0, match.start())
        and not _UZBEK_NEGATED_VERB.search(match[0])
    ]


_SENTENCE = re.compile(r"([^.!?\n…]+)([.!?\n…]*)")


def _stated_purchase_facts(text: str) -> list[PurchaseEvidence]:
    """Purchase facts from statements only; a question sentence asserts nothing."""
    facts = []
    for sentence in _SENTENCE.finditer(text):
        if "?" not in sentence[2]:
            facts.extend(purchase_facts(text, *sentence.span(1)))
    return facts


def _propose_purchase(
    turn: TurnInput,
    text: str,
    facts: list[PurchaseEvidence],
    kinds: Mapping[str, str],
    known: dict[str, dict[Field, FactValue]],
    pending: PendingQuestion | None,
    result: TurnAnalysis,
) -> None:
    """Bind purchase facts to one item; a second item or an unclear one gets no guess."""
    result["journey"] = "purchase"
    if not facts:
        return
    items = [scope for scope, kind in kinds.items() if kind == "purchase_item"]
    active = turn["active_scope_id"]
    if not items or NEW_ITEM.search(text):
        scope_id = f"new:{turn['turn_id']}:purchase_item:1"
        result["proposed_scopes"].append(Scope(scope_id=scope_id, kind="purchase_item"))
    elif active is not None and active in items:
        scope_id = active
    elif len(items) == 1:
        scope_id = items[0]
    else:
        return
    for field in _PURCHASE_FIELDS:
        matching = [fact for fact in facts if fact["field"] == field]
        if len({fact["value"] for fact in matching}) != 1:
            continue
        fact = matching[0]
        previous = known.get(scope_id, {}).get(field)
        if previous == fact["value"]:
            continue
        kind: ProposalKind
        if previous not in (None, "unknown"):
            kind = "correction"
        elif pending is not None and (pending["field"], pending["scope_id"]) == (field, scope_id):
            kind = "answer_to_pending"
        else:
            kind = "new"
        result["fact_proposals"].append(FactProposal(**fact, scope_id=scope_id, kind=kind))
    result["fact_proposals"].sort(key=lambda fact: fact["start"])


def retrieval_journey(question: str, locale: AnswerLocale) -> Literal["wages", "purchase"] | None:
    """Route one question without session state, falling back to full search on ambiguity."""
    turn = analyze_turn(
        TurnInput(
            turn_id="retrieval",
            question=question,
            answer_locale=locale,
            scopes=[],
            active_scope_id=None,
            pending_question=None,
            confirmed_facts=[],
        )
    )
    journey = turn["journey"]
    return journey if journey == "wages" or journey == "purchase" else None


def risk_cue_codes(text: str) -> list[str]:
    """Risk cue codes Analyze finds in one message, independent of search and the model."""
    return sorted({cue["code"] for cue in _dismissal_cues(text.translate(APOSTROPHES))})


def analyze_turn(turn: TurnInput) -> TurnAnalysis:
    """Propose wage or purchase facts and risk cues using only this turn and supplied state."""
    question = turn["question"]
    # Replace only one-code-point apostrophes and match case-insensitively in place.
    text = question.translate(APOSTROPHES)
    result = TurnAnalysis(
        journey="unknown",
        input_language=detect_input_language(question),
        proposed_scopes=[],
        fact_proposals=[],
        risk_cues=_dismissal_cues(text),
    )
    kinds = {scope["scope_id"]: scope["kind"] for scope in turn["scopes"]}
    known: dict[str, dict[Field, FactValue]] = {scope: {} for scope in kinds}
    for prior in turn["confirmed_facts"]:
        if prior["scope_id"] in known:
            known[prior["scope_id"]][prior["field"]] = prior["value"]
    confirmed = {scope: values for scope, values in known.items() if kinds[scope] == "pay_period"}

    explicit_correction = _CORRECTION.search(text) is not None
    pending = turn["pending_question"]
    if pending is not None and pending["scope_id"] in known:
        reply = _short_reply(text, pending["field"])
        if reply is not None:
            scope_id = pending["scope_id"]
            previous = known[scope_id].get(reply["field"])
            kind: ProposalKind = "answer_to_pending"
            if (
                explicit_correction
                and previous not in (None, "unknown", reply["value"])
                and reply["value"] != "unknown"
            ):
                kind = "correction"
            result["journey"] = "wages" if kinds[scope_id] == "pay_period" else "purchase"
            result["fact_proposals"].append(FactProposal(**reply, scope_id=scope_id, kind=kind))
            return result

    has_wage_word = _WAGE_WORD.search(text) is not None
    legacy_journey, domain = classify(question, [])
    stated = _stated_purchase_facts(text)
    active = turn["active_scope_id"]
    on_item = active is not None and kinds.get(active) == "purchase_item"
    if (
        legacy_journey == "purchase"
        or _PURCHASE_CUE.search(text)
        or PURCHASE_CUE.search(text)
        # A seller or a day count alone is not a purchase: "Kichik do'konim bor" is a shop owner.
        or any(fact["field"] == "defect_reported" for fact in stated)
        or (on_item and stated)
    ):
        if has_wage_word or _EMPLOYMENT_CUE.search(text):
            # Employment context makes the purchase cues ambiguous.
            result["journey"] = "mixed"
        else:
            _propose_purchase(turn, text, stated, kinds, known, pending, result)
        return result
    if not has_wage_word and domain not in ("wages", "employment", "other"):
        return result

    grouped = _by_month(_clause_facts(text))
    has_facts = any(grouped.values())
    if not has_wage_word and not (has_facts and (confirmed or _PAYMENT_VERB.search(text))):
        return result
    result["journey"] = "wages"
    known_periods = confirmed
    if len(grouped) > 1:
        # One unnamed active period could refer to any of the mentioned months.
        known_periods = {
            scope: values
            for scope, values in confirmed.items()
            if isinstance(values.get("payment_month"), int)
        }
    resolved: list[str] = []
    for month, facts in grouped.items():
        years = {fact["value"] for fact in facts if fact["field"] == "payment_year"}
        if len(years) > 1:
            continue
        year = next(iter(years), None)
        candidates = _compatible_scopes(
            known_periods,
            month,
            year if isinstance(year, int) and not explicit_correction else None,
        )
        if (
            explicit_correction
            and len(grouped) == 1
            and active is not None
            and active in known_periods
        ):
            # "Adashdim, sentabr edi" revises the period under discussion.
            scope_id = active
        elif active is not None and active in candidates:
            scope_id = active
        elif len(candidates) == 1:
            scope_id = candidates[0]
        elif candidates:
            continue
        elif facts:
            scope_id = f"new:{turn['turn_id']}:pay_period:{len(result['proposed_scopes']) + 1}"
            result["proposed_scopes"].append(Scope(scope_id=scope_id, kind="pay_period"))
        else:
            continue

        resolved.append(scope_id)
        for field in ("payment_month", "payment_year", "payment_status"):
            fact = _single_value(facts, field)
            if fact is None:
                continue
            previous = confirmed.get(scope_id, {}).get(field)
            if previous == fact["value"]:
                continue
            if previous not in (None, "unknown"):
                kind = "correction"
            elif pending is not None and (pending["field"], pending["scope_id"]) == (
                field,
                scope_id,
            ):
                kind = "answer_to_pending"
            else:
                kind = "new"
            result["fact_proposals"].append(FactProposal(**fact, scope_id=scope_id, kind=kind))

    result["fact_proposals"].sort(key=lambda fact: fact["start"])
    if len(grouped) == 1 and resolved:
        for cue in result["risk_cues"]:
            cue["scope_id"] = resolved[0]
    return result
