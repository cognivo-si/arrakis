"""Shared verifier test cases: the rules the Go verifier must reproduce exactly.

``build_cases()`` returns cases of a request, a model reply (a parsed
``GenerateResponse`` or raw text) and the expected verdict, written out by hand per
rule rather than read back from the code. ``contracts/verifier_cases.json`` holds them;
Go vendors that file pinned by commit and runs every case in its own tests, so a rule
added on one side fails CI until the other side matches. Excerpt cases cover the
passage-building rule for provisions longer than a passage.

Regenerate after changing a rule (and bump ``VERIFIER_VERSION``):

    python -m huquqim_ml.generate.conformance src/huquqim_ml/contracts/verifier_cases.json
"""

import copy
import json
import sys
from pathlib import Path
from typing import Any, cast

from huquqim_ml.common.text import excerpt
from huquqim_ml.generate.request import GenerateRequest
from huquqim_ml.generate.verify import VERIFIER_VERSION, Verification, verify_response

P1 = "case-P1-v1"
P2 = "case-P2-v1"
CARD = "case-card-1"
P1_TEXT = (
    "SINTETIK MATN. Ijaraga beruvchi shartnomani muddatidan oldin bekor qilish uchun "
    "ijarachini kamida bir oy oldin yozma ogohlantiradi. Ijarachining huquqlari kafolatlanadi."
)
P2_TEXT = (
    "SINTETIK MATN. Ijara haqi har oyning 10-kunigacha toʻlanadi, agar shartnomada boshqa "
    "muddat belgilanmagan boʻlsa."
)
CARD_TEXT = "SINOV KARTASI. Tuman sudiga 30 kun ichida da'vo arizasi beriladi."
NOTICE = "ijarachini kamida bir oy oldin yozma ogohlantiradi"
DUE = "Ijara haqi har oyning 10-kunigacha toʻlanadi"
CONDITION = "agar shartnomada boshqa muddat belgilanmagan boʻlsa"
QUESTION = "Shartnomada to'lov muddati yozilganmi?"


def _request(mode: str = "plain") -> dict[str, Any]:
    request: dict[str, Any] = {
        "request_id": "case-request",
        "release_id": "case-release",
        "question": "Uy egasi ertaga chiqib keting deyapti. Mumkinmi?",
        "history": [],
        "locale": "uz_latn",
        "facts": [],
        "domain": "housing",
        "passages": [
            {
                "provision_version_id": pid,
                "act_title": "Sintetik kodeks",
                "locator": locator,
                "source_language": "uz_latn",
                "text": text,
            }
            for pid, locator, text in ((P1, "7-modda", P1_TEXT), (P2, "12-modda", P2_TEXT))
        ],
    }
    if mode in ("interview", "plan"):
        request |= {"desired_outcome": "Uyda qolish", "interview": [], "questions_left": 2}
    if mode == "plan":
        request["procedure_cards"] = [{"card_id": CARD, "title": "Ijara nizosi", "text": CARD_TEXT}]
    return request


def _claim(text: str, *citations: tuple[str, str]) -> dict[str, Any]:
    return {
        "text": text,
        "citations": [{"provision_version_id": p, "quote": q} for p, q in citations],
    }


def _reply(*claims: dict[str, Any], mode: str = "plain", **changes: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "request_id": "case-request",
        "model_revision": "case-llm",
        "abstain": False,
        "claims": list(claims),
        "follow_up_question": None,
        "risk_flags": [],
    }
    if mode in ("interview", "plan"):
        body["follow_up"] = None
    if mode == "plan":
        body["plan"] = None
    return body | changes


GOOD = _claim("Bir oy oldin yozma ogohlantirish kerak.", (P1, NOTICE))


def _follow_up(quote: str = CONDITION, text: str = QUESTION, **extra: Any) -> dict[str, Any]:
    return {
        "text": text,
        "condition": {"provision_version_id": P2, "quote": quote},
        "options": ["Ha", "Yo'q"],
    } | extra


def _asked(question: str, quote: str) -> dict[str, Any]:
    return {
        "question": question,
        "condition": {"provision_version_id": P2, "quote": quote},
        "answer": "unknown",
    }


def _step(text: str, source: str = CARD, quote: str = "Tuman sudiga 30 kun ichida") -> Any:
    return {"kind": "action", "text": text, "citations": [{"source_id": source, "quote": quote}]}


def _expect(
    outcome: str,
    kept: int = 0,
    dropped: dict[str, int] | None = None,
    **changes: Any,
) -> dict[str, Any]:
    return {
        "outcome": outcome,
        "kept_claims": kept,
        "dropped": dropped or {},
        "invalid": None,
        "follow_up_kept": False,
        "follow_up_dropped": None,
        "plan_steps_kept": None,
        "plan_dropped": {},
    } | changes


def build_cases() -> dict[str, Any]:
    """Every verifier case, with the version of the rules it describes."""
    interview = _request("interview")
    cases: list[tuple[str, str, dict[str, Any], Any, dict[str, Any]]] = [
        # rules 1-3: citations and quotes
        ("claim-kept", "exact quote", _request(), _reply(GOOD), _expect("answer", 1)),
        (
            "claim-whitespace",
            "only whitespace may differ",
            _request(),
            _reply(_claim("Ogohlantirish.", (P1, "ijarachini  kamida\nbir oy oldin"))),
            _expect("answer", 1),
        ),
        (
            "claim-not-found",
            "quote must be a substring",
            _request(),
            _reply(_claim("Jarima.", (P1, "ijarachiga jarima to'laydi"))),
            _expect("limited", 0, {"quote_not_found": 1}),
        ),
        (
            "claim-apostrophe",
            "apostrophe-only difference is still dropped, counted apart",
            _request(),
            _reply(_claim("Muddat.", (P2, "Ijara haqi har oyning 10-kunigacha to'lanadi"))),
            _expect("limited", 0, {"apostrophe_mismatch": 1}),
        ),
        (
            "claim-short",
            "quote of at least 10 characters after squashing whitespace",
            _request(),
            _reply(_claim("Qisqa.", (P1, "bir       oy"))),
            _expect("limited", 0, {"short_quote": 1}),
        ),
        (
            "claim-unknown-passage",
            "citation names a passage of this request",
            _request(),
            _reply(_claim("Boshqa.", ("case-P9-v1", NOTICE))),
            _expect("limited", 0, {"unknown_passage": 1}),
        ),
        (
            "claim-one-bad-citation",
            "one failing citation drops the whole claim",
            _request(),
            _reply(_claim("Ikkalasi.", (P1, NOTICE), (P1, "mavjud bo'lmagan matn bu yerda"))),
            _expect("limited", 0, {"quote_not_found": 1}),
        ),
        # claim wording (verifier-v2)
        (
            "claim-number-unsupported",
            "a number in the claim must be in a quote or cited locator",
            _request(),
            _reply(_claim("Uch oy, ya'ni 3 oy oldin ogohlantiriladi.", (P1, NOTICE))),
            _expect("limited", 0, {"unsupported_number": 1}),
        ),
        (
            "claim-number-in-locator",
            "numbers of the cited locator are allowed",
            _request(),
            _reply(_claim("7-moddaga ko'ra bir oy oldin.", (P1, NOTICE))),
            _expect("answer", 1),
        ),
        (
            "claim-number-in-quote",
            "numbers of the quote are allowed",
            _request(),
            _reply(_claim("Ijara haqi 10-kungacha to'lanadi.", (P2, DUE))),
            _expect("answer", 1),
        ),
        (
            "claim-number-word-in-quote",
            "a number the quote writes as a word supports the same digits",
            _request(),
            _reply(_claim("Kamida 1 oy oldin yozma ogohlantiriladi.", (P1, NOTICE))),
            _expect("answer", 1),
        ),
        (
            "claim-number-word-mismatch",
            "a number word supports only its own value",
            _request(),
            _reply(_claim("Kamida 2 oy oldin yozma ogohlantiriladi.", (P1, NOTICE))),
            _expect("limited", 0, {"unsupported_number": 1}),
        ),
        (
            "claim-certainty-uz",
            "a certainty word must be in the quote",
            _request(),
            _reply(_claim("Siz albatta bir oy oldin ogohlantirilasiz.", (P1, NOTICE))),
            _expect("limited", 0, {"unsupported_certainty": 1}),
        ),
        (
            "claim-certainty-ru",
            "certainty words are matched in Russian too",
            _request(),
            _reply(_claim("Вы выиграете: предупреждают за месяц.", (P1, NOTICE))),
            _expect("limited", 0, {"unsupported_certainty": 1}),
        ),
        (
            "claim-certainty-in-quote",
            "a certainty word the law itself uses is allowed",
            _request(),
            _reply(
                _claim(
                    "Ijarachining huquqlari kafolatlanadi.",
                    (P1, "Ijarachining huquqlari kafolatlanadi"),
                )
            ),
            _expect("answer", 1),
        ),
        # rules 4-5 and invalid replies
        (
            "risk-flag",
            "any risk flag means professional help",
            _request(),
            _reply(GOOD, risk_flags=["dismissal"]),
            _expect("professional_help", 0),
        ),
        (
            "abstain",
            "abstention is limited",
            _request(),
            _reply(abstain=True),
            _expect("limited", 0),
        ),
        (
            "invalid-json",
            "text that is not JSON",
            _request(),
            "not json",
            _expect("limited", 0, invalid="invalid_json"),
        ),
        (
            "invalid-schema",
            "reply breaking the response schema",
            _request(),
            {"request_id": "case-request"},
            _expect("limited", 0, invalid="schema"),
        ),
        (
            "invalid-request-id",
            "reply for another request",
            _request(),
            _reply(GOOD, request_id="other-request"),
            _expect("limited", 0, invalid="request_id_mismatch"),
        ),
        # rules 7-10: interview follow-ups
        (
            "follow-up-kept",
            "condition quote verified",
            interview,
            _reply(GOOD, mode="interview", follow_up=_follow_up()),
            _expect("answer", 1, follow_up_kept=True),
        ),
        (
            "follow-up-not-found",
            "condition quote must be a substring",
            interview,
            _reply(GOOD, mode="interview", follow_up=_follow_up("shartnoma yozma tuzilmagan")),
            _expect("answer", 1, follow_up_dropped="quote_not_found"),
        ),
        (
            "follow-up-overlap",
            "same passage, overlapping condition: already asked",
            interview | {"interview": [_asked("Muddat bormi?", "boshqa muddat belgilanmagan")]},
            _reply(GOOD, mode="interview", follow_up=_follow_up()),
            _expect("answer", 1, follow_up_dropped="already_asked"),
        ),
        (
            "follow-up-same-text",
            "same question text after folding case, apostrophes, spaces, end punctuation",
            interview | {"interview": [_asked("  SHARTNOMADA TOʻLOV MUDDATI YOZILGANMI ", DUE)]},
            _reply(GOOD, mode="interview", follow_up=_follow_up()),
            _expect("answer", 1, follow_up_dropped="already_asked"),
        ),
        (
            "follow-up-budget",
            "no questions left",
            interview | {"questions_left": 0},
            _reply(GOOD, mode="interview", follow_up=_follow_up()),
            _expect("answer", 1, follow_up_dropped="budget_spent"),
        ),
        (
            "follow-up-with-referral",
            "a verified follow-up survives professional help",
            interview,
            _reply(GOOD, mode="interview", follow_up=_follow_up(), risk_flags=["court"]),
            _expect("professional_help", 0, follow_up_kept=True),
        ),
        # rules 11-14: plans
        (
            "plan-step-kept",
            "step quoting a procedure card",
            _request("plan"),
            _reply(
                GOOD,
                mode="plan",
                plan={
                    "options": [
                        {
                            "title": "Sud",
                            "fits_goal": True,
                            "steps": [_step("30 kun ichida sudga murojaat qiling.")],
                        }
                    ]
                },
            ),
            _expect("answer", 1, plan_steps_kept=1),
        ),
        (
            "plan-step-number",
            "a number in a step must be in its quotes",
            _request("plan"),
            _reply(
                GOOD,
                mode="plan",
                plan={
                    "options": [
                        {
                            "title": "Sud",
                            "fits_goal": True,
                            "steps": [_step("10 kun ichida sudga murojaat qiling.")],
                        }
                    ]
                },
            ),
            _expect(
                "answer",
                1,
                plan_steps_kept=None,
                plan_dropped={"unsupported_number": 1, "empty_option": 1},
            ),
        ),
        (
            "plan-claim-cites-card",
            "claims may cite passages only, never cards",
            _request("plan"),
            _reply(_claim("Sudga boring.", (CARD, "Tuman sudiga 30 kun ichida")), mode="plan"),
            _expect("limited", 0, {"unknown_passage": 1}),
        ),
        (
            "plan-without-answer",
            "no plan when the outcome is limited",
            _request("plan"),
            _reply(
                mode="plan",
                abstain=True,
                plan={
                    "options": [
                        {
                            "title": "Sud",
                            "fits_goal": True,
                            "steps": [_step("30 kun ichida sudga murojaat qiling.")],
                        }
                    ]
                },
            ),
            _expect("limited", 0, plan_dropped={"no_answer": 1}),
        ),
    ]
    return {
        "verifier_version": VERIFIER_VERSION,
        "cases": [
            {"id": case_id, "rule": rule, "request": request, "reply": reply, "expected": exp}
            for case_id, rule, request, reply, exp in cases
        ],
        "excerpt_cases": _excerpt_cases(),
    }


def _excerpt_cases() -> list[dict[str, Any]]:
    filler = "".join(f"{n}. Umumiy qoida bayon etiladi.\n" for n in range(40))
    target = "Chet el fuqarosi uch kun ichida ro'yxatdan o'tadi.\n"
    rows = [
        ("excerpt-best-window", filler + target + filler, "chet el fuqarosi ro'yxatdan", 600),
        ("excerpt-earliest-on-tie", filler + filler, "mavzu yo'q", 500),
        ("excerpt-one-long-line", " ".join(f"Gap {n} qoida." for n in range(200)), "Gap 150", 300),
    ]
    return [
        {
            "id": case_id,
            "text": text,
            "focus": focus,
            "limit": limit,
            "expected": excerpt(text, focus, limit),
        }
        for case_id, text, focus, limit in rows
    ]


def observed(verification: Verification) -> dict[str, Any]:
    """The comparable part of a verification, in the cases' ``expected`` shape."""
    return {
        "outcome": verification.outcome,
        "kept_claims": len(verification.claims),
        "dropped": dict(sorted(verification.dropped.items())),
        "invalid": verification.invalid,
        "follow_up_kept": verification.follow_up is not None,
        "follow_up_dropped": verification.follow_up_dropped,
        "plan_steps_kept": (
            None
            if verification.plan is None
            else sum(len(option.steps) for option in verification.plan)
        ),
        "plan_dropped": dict(sorted(verification.plan_dropped.items())),
    }


def check(case: dict[str, Any]) -> dict[str, Any]:
    request = cast(GenerateRequest, copy.deepcopy(case["request"]))
    return observed(verify_response(request, case["reply"]))


def dumps(cases: dict[str, Any]) -> str:
    return json.dumps(cases, ensure_ascii=False, indent=1, sort_keys=True) + "\n"


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(dumps(build_cases()), encoding="utf-8")
