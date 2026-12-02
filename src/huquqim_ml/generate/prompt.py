"""The Generate prompt and the JSON shape the model must reply with.

Passages are numbered, and the model cites them by number. The service maps the
numbers back to ``provision_version_id`` values, so the model never has to copy
long identifiers, and an invented number fails verification.

An interview-mode request (one with an ``interview`` list) gets prompt ``generate-v3``:
the follow-up becomes an object that quotes the condition in the law it checks.
"""

from typing import Any

from huquqim_ml.contracts import load_schema
from huquqim_ml.generate.request import GenerateRequest, is_interview

PROMPT_VERSION = "generate-v2"
INTERVIEW_PROMPT_VERSION = "generate-v3"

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
{follow_up_rules}\
- risk_flags is usually empty. Add a flag only when the person describes their own situation \
with that risk: they were dismissed or told they will be (dismissal), they have a court case \
(court), a legal deadline is about to pass (deadline), a criminal matter (criminal), a child \
custody dispute (custody), a large sum at stake (large_amount), violence or threats \
(violence), or another serious personal risk (other_high). A general question about what \
the law says gets no flags.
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
- Never ask about a fact already in the interview so far. If an answer is "unknown", do not \
ask again; write claims that depend on it as "If ..., then ...".
- If no questions are left, follow_up is null.
- If the person states a goal, put the claims most relevant to it first. Never promise that \
the goal will be reached.
"""


def prompt_version(request: GenerateRequest) -> str:
    """The prompt version a request is answered with."""
    return INTERVIEW_PROMPT_VERSION if is_interview(request) else PROMPT_VERSION


def build_messages(request: GenerateRequest) -> list[dict[str, str]]:
    """Return chat messages: rules, earlier turns, then the question with numbered passages."""
    language = LANGUAGES[request["locale"]]
    interview = is_interview(request)
    rules = INTERVIEW_RULES if interview else FOLLOW_UP_RULES
    passages = "\n\n".join(
        f"[{number}]\nSource: {p['act_title']}, {p['locator']}\nText: {p['text'].strip()}"
        for number, p in enumerate(request["passages"], start=1)
    )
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
    """The goal, the questions already asked with their answers, and the question budget."""
    lines = []
    if request.get("desired_outcome"):
        lines.append(f"Goal: {request['desired_outcome']}")
    steps = request.get("interview", [])
    if steps:
        lines.append("Interview so far:")
        lines += [
            f"{n}. Q: {step['question']}\n   A: {step['answer']}"
            for n, step in enumerate(steps, start=1)
        ]
    lines.append(f"Questions left: {request.get('questions_left', 0)}")
    return "\n".join(lines) + "\n\n"


def reply_schema(passage_count: int, *, interview: bool = False) -> dict[str, Any]:
    """JSON Schema for the model's reply, with no references so any runtime can enforce it."""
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
    return {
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
