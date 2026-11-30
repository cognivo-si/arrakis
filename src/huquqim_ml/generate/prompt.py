"""The Generate prompt and the JSON shape the model must reply with.

Passages are numbered, and the model cites them by number. The service maps the
numbers back to ``provision_version_id`` values, so the model never has to copy
long identifiers, and an invented number fails verification.
"""

from typing import Any

from huquqim_ml.contracts import load_schema
from huquqim_ml.generate.request import GenerateRequest

PROMPT_VERSION = "generate-v2"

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
- If the answer depends on a fact the person did not give, ask one short follow_up_question; \
otherwise follow_up_question is null.
- risk_flags is usually empty. Add a flag only when the person describes their own situation \
with that risk: they were dismissed or told they will be (dismissal), they have a court case \
(court), a legal deadline is about to pass (deadline), a criminal matter (criminal), a child \
custody dispute (custody), a large sum at stake (large_amount), violence or threats \
(violence), or another serious personal risk (other_high). A general question about what \
the law says gets no flags.
- Write claims and the follow-up question in {language}.
"""


def build_messages(request: GenerateRequest) -> list[dict[str, str]]:
    """Return chat messages: rules, earlier turns, then the question with numbered passages."""
    language = LANGUAGES[request["locale"]]
    passages = "\n\n".join(
        f"[{number}]\nSource: {p['act_title']}, {p['locator']}\nText: {p['text'].strip()}"
        for number, p in enumerate(request["passages"], start=1)
    )
    messages = [{"role": "system", "content": SYSTEM_PROMPT.format(language=language)}]
    messages += [{"role": turn["role"], "content": turn["text"]} for turn in request["history"]]
    messages.append(
        {"role": "user", "content": f"Question: {request['question']}\n\nPassages:\n\n{passages}"}
    )
    return messages


def reply_schema(passage_count: int) -> dict[str, Any]:
    """JSON Schema for the model's reply, with no references so any runtime can enforce it."""
    risk_flags = load_schema("generate")["definitions"]["RiskFlag"]["enum"]
    citation = {
        "type": "object",
        "additionalProperties": False,
        "required": ["passage", "quote"],
        "properties": {
            "passage": {"type": "integer", "minimum": 1, "maximum": passage_count},
            "quote": {"type": "string", "minLength": 10, "maxLength": 600},
        },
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
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["abstain", "claims", "follow_up_question", "risk_flags"],
        "properties": {
            "abstain": {"type": "boolean"},
            "claims": {"type": "array", "maxItems": 8, "items": claim},
            "follow_up_question": {"type": ["string", "null"], "maxLength": 300},
            # No uniqueItems: LM Studio's grammar rejects it; the service drops duplicates.
            "risk_flags": {"type": "array", "items": {"type": "string", "enum": risk_flags}},
        },
    }
