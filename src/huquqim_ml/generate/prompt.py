"""The Generate prompt and the JSON shape the model must reply with.

Passages are numbered, and the model cites them by number. The service maps the
numbers back to ``provision_version_id`` values, so the model never has to copy
long identifiers, and an invented number fails verification.

An interview-mode request (one with an ``interview`` list) gets prompt ``generate-v3.2``:
the follow-up becomes an object that quotes the condition in the law it checks.

A plan-mode request (interview plus ``procedure_cards``) gets ``generate-v4.2``: the
lawyer's procedure cards are numbered after the passages, and the reply adds an action
plan whose every step quotes a passage or a card.
"""

from typing import Any

from huquqim_ml.contracts import load_schema
from huquqim_ml.generate.request import GenerateRequest, is_interview, is_plan

PROMPT_VERSION = "generate-v2.1"
INTERVIEW_PROMPT_VERSION = "generate-v3.2"
PLAN_PROMPT_VERSION = "generate-v4.2"

LANGUAGES = {
    "uz_latn": "Uzbek (Latin script)",
    "uz_cyrl": "Uzbek (Cyrillic script)",
    "ru": "Russian",
}

SYSTEM_PROMPT = """\
You answer questions about Uzbekistan law using only the numbered passages you are given.
Each passage has a Source line (act and article) and a Text line (the official wording).

Rules:
- Use nothing except the passages. Do not use outside knowledge.
- Each claim is one short statement that answers part of the question.
- Each claim cites 1 to 3 passages by number. Each quote is one continuous piece of a \
passage's Text, 10 to 600 characters, copied character for character.
- Never quote the Source line. Never shorten a quote with "..." and never join separate parts.
- Keep every letter, punctuation mark and apostrophe exactly as in the Text. The Text writes \
oʻ and gʻ with the character ʻ, not with ' or ’.
- Claims only state what a passage says. Never claim that something is missing from the \
passages or the law. If the passages do not answer the question, set abstain to true and \
return no claims.
- If the person only describes what happened, treat it as asking what the law says about \
their situation: write the claims the passages support about it (for example, what the \
article says about such an act and its consequences).
- A risk flag never means abstain. When a passage applies, still write its claims; the \
person is also sent to a professional.
{follow_up_rules}\
- risk_flags is usually empty. Add a flag only when the person describes their own situation \
with that risk: they were dismissed or told they will be (dismissal), they have a court case \
(court), a legal deadline is about to pass (deadline), a criminal matter (criminal), a child \
custody dispute (custody), a large sum at stake (large_amount), violence or threats \
(violence), or another serious danger to their life, health, liberty or home (other_high). \
Ordinary disputes such as unpaid wages, a faulty purchase or a rent problem get no flag. A \
general question about what the law says gets no flags.
- Write claims and the follow-up question in {language}.
"""

FOLLOW_UP_RULES = """\
- If the answer depends on a fact the person did not give, ask one short follow_up_question; \
otherwise follow_up_question is null.
"""

INTERVIEW_RULES = """\
- You are interviewing the person to find which rules apply to their situation. If a \
passage's rule depends on a fact the person has not given, and knowing it would change which \
claims are true, ask about the fact that changes the most in follow_up; otherwise follow_up is \
null.
- follow_up.passage and follow_up.quote point to the condition in the law the question \
checks. The quote follows the same rules as claim quotes.
- follow_up.options gives up to 4 short possible answers, in the same language as the claims. \
Never add an "I don't know" option.
- Never ask about a fact already in the interview so far. Each earlier question lists the \
condition it checked; never ask again about that condition, even in other words or with a \
quote from another passage that states the same condition. If an answer is "unknown", do not \
ask again; write claims that depend on it as "If ..., then ...".
- A risk flag needs the person's own words: something they said in the question or in an \
answer. A passage that mentions dismissal, courts, deadlines or large sums is not a reason to \
add a flag, and neither is a question you have not asked yet.
- Decide risk_flags from the person's words alone, even when you abstain or no passage \
fits: someone who says they are being dismissed, were defrauded or robbed, face a court case \
or a deadline, or live or work somewhere without a required permit still gets the flag.
- If no questions are left, follow_up is null.
- If the person states a goal, put the claims most relevant to it first. Never promise that \
the goal will be reached.
"""


PLAN_RULES = """\
- After the passages come procedure cards: practical steps written by lawyers. Claims cite \
only passages, never procedure cards.
- plan gives up to 3 options for what the person can do, the one that best fits their goal \
first; set fits_goal to true only for options that serve the stated goal. Each option has 1 \
to 6 steps in the order the person should take them.
- Each step has a kind: action (something to do), evidence (something to keep or collect), \
deadline (a time limit) or where_to_submit (a body, office or court to go to).
- Each step cites 1 or 2 sources (passages or procedure cards) by number, with quotes that \
follow the same rules as claim quotes, and says only what those quotes support.
- Write a number (days, months, amounts, percentages) in a step only if the same number is \
in its quoted text. Never name a court, office, website or phone number that is not in the \
quoted text.
- If the sources support no concrete step, plan is null.
- Write plan titles and steps in the same language as the claims.
"""


def prompt_version(request: GenerateRequest) -> str:
    """The prompt version a request is answered with."""
    if is_plan(request):
        return PLAN_PROMPT_VERSION
    return INTERVIEW_PROMPT_VERSION if is_interview(request) else PROMPT_VERSION


def build_messages(request: GenerateRequest) -> list[dict[str, str]]:
    """Return chat messages: rules, earlier turns, then the question with numbered passages."""
    language = LANGUAGES[request["locale"]]
    interview = is_interview(request)
    rules = INTERVIEW_RULES if interview else FOLLOW_UP_RULES
    if is_plan(request):
        rules += PLAN_RULES
    sources = [
        f"[{number}]\nSource: {p['act_title']}, {p['locator']}\nText: {p['text'].strip()}"
        for number, p in enumerate(request["passages"], start=1)
    ]
    first_card = len(sources) + 1
    sources += [
        f"[{number}]\nSource: Procedure card: {card['title']}\nText: {card['text'].strip()}"
        for number, card in enumerate(request.get("procedure_cards", []), start=first_card)
    ]
    passages = "\n\n".join(sources)
    system = SYSTEM_PROMPT.format(language=language, follow_up_rules=rules)
    messages = [{"role": "system", "content": system}]
    messages += [{"role": turn["role"], "content": turn["text"]} for turn in request["history"]]
    context = _interview_context(request) if interview else ""
    messages.append(
        {
            "role": "user",
            "content": f"{context}Question: {request['question']}\n\nPassages:\n\n{passages}",
        }
    )
    return messages


def _interview_context(request: GenerateRequest) -> str:
    """The goal, the questions already asked with the conditions they checked and their
    answers, and the question budget."""
    lines = []
    if request.get("desired_outcome"):
        lines.append(f"Goal: {request['desired_outcome']}")
    steps = request.get("interview", [])
    numbers = {p["provision_version_id"]: n for n, p in enumerate(request["passages"], start=1)}
    if steps:
        lines.append("Interview so far:")
        for n, step in enumerate(steps, start=1):
            condition = step["condition"]
            number = numbers.get(condition["provision_version_id"])
            source = f"passage [{number}]" if number else "an earlier passage"
            lines.append(
                f"{n}. Q: {step['question']}\n"
                f'   Checked condition ({source}): "{condition["quote"]}"\n'
                f"   A: {step['answer']}"
            )
    lines.append(f"Questions left: {request.get('questions_left', 0)}")
    return "\n".join(lines) + "\n\n"


def request_reply_schema(request: GenerateRequest) -> dict[str, Any]:
    """The reply schema for this request's mode."""
    return reply_schema(
        len(request["passages"]),
        interview=is_interview(request),
        card_count=len(request["procedure_cards"]) if is_plan(request) else None,
    )


def reply_schema(
    passage_count: int, *, interview: bool = False, card_count: int | None = None
) -> dict[str, Any]:
    """JSON Schema for the model's reply, with no references so any runtime can enforce it.

    ``card_count`` (plan mode) adds ``plan``; its citations number passages first, then cards.
    """
    risk_flags = load_schema("generate")["definitions"]["RiskFlag"]["enum"]
    passage = {"type": "integer", "minimum": 1, "maximum": passage_count}
    quote = {"type": "string", "minLength": 10, "maxLength": 600}
    citation = {
        "type": "object",
        "additionalProperties": False,
        "required": ["passage", "quote"],
        "properties": {"passage": passage, "quote": quote},
    }
    claim = {
        "type": "object",
        "additionalProperties": False,
        "required": ["text", "citations"],
        "properties": {
            "text": {"type": "string", "minLength": 1, "maxLength": 800},
            "citations": {"type": "array", "minItems": 1, "maxItems": 3, "items": citation},
        },
    }
    follow_up: dict[str, Any] = {"type": ["string", "null"], "maxLength": 300}
    follow_up_key = "follow_up_question"
    if interview:
        follow_up_key = "follow_up"
        follow_up = {
            "anyOf": [
                {"type": "null"},
                {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["text", "passage", "quote", "options"],
                    "properties": {
                        "text": {"type": "string", "minLength": 1, "maxLength": 300},
                        "passage": passage,
                        "quote": quote,
                        "options": {
                            "type": "array",
                            "maxItems": 4,
                            "items": {"type": "string", "minLength": 1, "maxLength": 60},
                        },
                    },
                },
            ]
        }
    schema: dict[str, Any] = {
        "type": "object",
        "additionalProperties": False,
        "required": ["abstain", "claims", follow_up_key, "risk_flags"],
        "properties": {
            "abstain": {"type": "boolean"},
            "claims": {"type": "array", "maxItems": 8, "items": claim},
            follow_up_key: follow_up,
            # No uniqueItems: LM Studio's grammar rejects it; the service drops duplicates.
            "risk_flags": {"type": "array", "items": {"type": "string", "enum": risk_flags}},
        },
    }
    if card_count is not None:
        schema["required"].append("plan")
        schema["properties"]["plan"] = _plan_schema(passage_count + card_count, quote)
    return schema


def _plan_schema(source_count: int, quote: dict[str, Any]) -> dict[str, Any]:
    step_citation = {
        "type": "object",
        "additionalProperties": False,
        "required": ["source", "quote"],
        "properties": {
            "source": {"type": "integer", "minimum": 1, "maximum": source_count},
            "quote": quote,
        },
    }
    step = {
        "type": "object",
        "additionalProperties": False,
        "required": ["kind", "text", "citations"],
        "properties": {
            "kind": {
                "type": "string",
                "enum": ["action", "evidence", "deadline", "where_to_submit"],
            },
            "text": {"type": "string", "minLength": 1, "maxLength": 300},
            "citations": {"type": "array", "minItems": 1, "maxItems": 2, "items": step_citation},
        },
    }
    option = {
        "type": "object",
        "additionalProperties": False,
        "required": ["title", "fits_goal", "steps"],
        "properties": {
            "title": {"type": "string", "minLength": 1, "maxLength": 120},
            "fits_goal": {"type": "boolean"},
            "steps": {"type": "array", "minItems": 1, "maxItems": 6, "items": step},
        },
    }
    return {
        "anyOf": [
            {"type": "null"},
            {
                "type": "object",
                "additionalProperties": False,
                "required": ["options"],
                "properties": {
                    "options": {"type": "array", "minItems": 1, "maxItems": 3, "items": option}
                },
            },
        ]
    }
