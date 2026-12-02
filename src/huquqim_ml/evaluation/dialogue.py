"""Scripted interview dialogues: a simulated person answers the model's follow-up questions.

Each dialogue has a story, the outcome the person wants, hidden facts and the provisions a
good answer should cite. Every turn searches again with the answers so far, asks the model
in interview mode, and verifies the reply. A verified follow-up is answered from the hidden
facts: the first fact whose ``about`` keyword appears in the question or its condition quote
supplies the answer, and a question that matches no fact gets "unknown".

The simulation is keyword-based, so it measures whether the model can ask verifiable,
non-repeating questions, not whether a real person would understand them.
"""

import hashlib
import json
import math
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, TypedDict

from huquqim_ml.analyze.service import UNKNOWN_ANSWER, interview_search_context, search_query
from huquqim_ml.analyze.turns import retrieval_journey
from huquqim_ml.common.io import json_line, json_lines, write_new_directory
from huquqim_ml.common.text import search_copy
from huquqim_ml.evaluation.run import _warm_up
from huquqim_ml.generate import Completer, build_request, generate, read_provisions
from huquqim_ml.generate.request import MAX_QUESTIONS, InterviewStep, Locale
from huquqim_ml.retrieval import DEFAULT_ANALYZER, Bm25Index
from huquqim_ml.retrieval.dense import (
    RETRIEVERS,
    BgeEncoder,
    DenseIndex,
    load_corpus_vectors,
    search_ranked,
)
from huquqim_ml.retrieval.scopes import JourneyScopeUnavailable

DIALOGUE_REPORT_SCHEMA_VERSION = "1"
GATE_VERIFIED_RATE = 0.9
GATE_REPEAT_RATE = 0.05
_LOCALES = ("uz_latn", "uz_cyrl", "ru")


class HiddenFact(TypedDict):
    about: list[str]
    answer: str


class Dialogue(TypedDict):
    id: str
    split: str
    locale: Locale
    domain: str
    story: str
    desired_outcome: str | None
    facts: list[HiddenFact]
    evidence_groups: list[list[str]]
    reviewed_by: str | None


@dataclass(frozen=True)
class TurnResult:
    dialogue_id: str
    turn: int
    questions_left: int
    retrieved: list[str]
    covered: bool
    retrieval_seconds: float
    model_called: bool = False
    seconds: float | None = None
    outcome: str | None = None
    claims_kept: int = 0
    dropped: dict[str, int] = field(default_factory=dict)
    cited: list[str] = field(default_factory=list)
    invalid: str | None = None
    follow_up_proposed: bool = False
    follow_up_dropped: str | None = None
    follow_up_text: str | None = None
    condition_provision: str | None = None
    answer: str | None = None
    error: str | None = None


@dataclass(frozen=True)
class DialogueResult:
    id: str
    domain: str
    locale: str
    reviewed: bool
    evidence_groups: list[list[str]]
    turns: list[TurnResult]


@dataclass(frozen=True)
class DialogueRun:
    results: list[DialogueResult]
    corpus_manifest_sha256: str
    max_questions: int
    vector_manifest_sha256: str | None = None
    warmup_seconds: float | None = None


def load_dialogues(path: Path) -> tuple[list[Dialogue], str]:
    """Return the dialogues in file order and the file's SHA-256; reject malformed rows."""
    content = path.read_bytes()
    dialogues: list[Dialogue] = []
    seen: set[str] = set()
    for number, line in enumerate(content.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"{path.name} line {number}: not JSON ({error.msg})") from None
        problem = _problem(row)
        if problem is None and row["id"] in seen:
            problem = f"duplicate id {row['id']!r}"
        if problem is not None:
            raise ValueError(f"{path.name} line {number}: {problem}")
        seen.add(row["id"])
        dialogues.append(row)
    if not dialogues:
        raise ValueError(f"{path.name} has no dialogues")
    return dialogues, hashlib.sha256(content).hexdigest()


def _problem(row: object) -> str | None:
    if not isinstance(row, dict):
        return "not an object"
    keys = set(Dialogue.__annotations__)
    if set(row) != keys:
        return f"fields must be exactly {sorted(keys)}"
    for key in ("id", "split", "domain", "story"):
        if not isinstance(row[key], str) or not row[key].strip():
            return f"{key} must be a non-empty string"
    if row["locale"] not in _LOCALES:
        return f"unsupported locale {row['locale']!r}"
    if row["desired_outcome"] is not None and not isinstance(row["desired_outcome"], str):
        return "desired_outcome must be a string or null"
    facts = row["facts"]
    if not isinstance(facts, list) or not all(_is_fact(fact) for fact in facts):
        return "facts must be objects with non-empty 'about' keywords and an 'answer'"
    groups = row["evidence_groups"]
    if (
        not isinstance(groups, list)
        or not groups
        or not all(isinstance(g, list) and g and all(isinstance(p, str) for p in g) for g in groups)
    ):
        return "evidence_groups must be non-empty lists of provision IDs"
    return None


def _is_fact(fact: object) -> bool:
    return (
        isinstance(fact, dict)
        and set(fact) == {"about", "answer"}
        and isinstance(fact["about"], list)
        and bool(fact["about"])
        and all(isinstance(word, str) and word.strip() for word in fact["about"])
        and isinstance(fact["answer"], str)
        and bool(fact["answer"].strip())
    )


def simulated_answer(dialogue: Dialogue, question: str, condition_quote: str) -> str:
    """Answer from the first hidden fact a keyword of which appears in the question or quote."""
    haystack = search_copy(f"{question} {condition_quote}")
    for fact in dialogue["facts"]:
        if any(search_copy(word) in haystack for word in fact["about"]):
            return fact["answer"]
    return UNKNOWN_ANSWER


def run_dialogues(
    corpus: Path,
    dialogues: Sequence[Dialogue],
    completer: Completer,
    *,
    max_questions: int = 3,
    top_k: int = 8,
    analyzer: str = DEFAULT_ANALYZER,
    retriever: str = "bm25",
    vectors: Path | None = None,
    model_dir: Path | None = None,
    dense_device: str = "cpu",
) -> DialogueRun:
    """Play every dialogue until the model stops asking or the question budget is spent."""
    if not 0 <= max_questions <= MAX_QUESTIONS:
        raise ValueError(f"max_questions must be 0 to {MAX_QUESTIONS}")
    if retriever not in RETRIEVERS:
        raise ValueError(f"unsupported retriever: {retriever}")
    if retriever != "bm25" and (vectors is None or model_dir is None):
        raise ValueError(f"{retriever} retrieval requires --vectors and --dense-model-dir")
    index = Bm25Index.from_corpus(corpus, analyzer)
    manifest = index.corpus_manifest_sha256 or ""
    provisions = read_provisions(corpus)
    unknown = sorted(
        {pid for d in dialogues for group in d["evidence_groups"] for pid in group}
        - provisions.keys()
    )
    if unknown:
        raise ValueError(f"dialogues name provisions that are not in the corpus: {unknown}")
    dense = None
    vector_manifest_sha256 = None
    if retriever != "bm25" and vectors is not None and model_dir is not None:
        passages, vector_manifest_sha256 = load_corpus_vectors(corpus, vectors, provisions)
        locators = {pid: row["article_locator"] for pid, row in provisions.items()}
        dense = DenseIndex(passages, locators, BgeEncoder(model_dir, dense_device))
    # One untimed call first, so a cold model does not inflate the first turn.
    warmup_seconds = _warm_up(completer)

    results = []
    for dialogue in dialogues:
        story = dialogue["story"]
        # Routing reads the story only, as Analyze does with the latest question.
        journey = retrieval_journey(story, dialogue["locale"])
        steps: list[InterviewStep] = []
        turns: list[TurnResult] = []
        for turn_number in range(max_questions + 1):
            questions_left = max_questions - len(steps)
            answers = interview_search_context(steps)
            started = time.perf_counter()
            try:
                hits = search_ranked(
                    index,
                    dense,
                    retriever,
                    search_query(story, answers),
                    top_k,
                    journey=journey,
                    input_locale=dialogue["locale"],
                    round_scores=True,
                )
            except JourneyScopeUnavailable:
                hits = []
            retrieved = [hit.provision_version_id for hit in hits]
            base = TurnResult(
                dialogue_id=dialogue["id"],
                turn=turn_number,
                questions_left=questions_left,
                retrieved=retrieved,
                covered=_covers(dialogue["evidence_groups"], retrieved),
                retrieval_seconds=round(time.perf_counter() - started, 4),
            )
            if not hits:
                turns.append(_with(base, outcome="limited", seconds=0.0))
                break
            request = build_request(
                request_id=f"dialogue-{dialogue['id']}-{turn_number}",
                release_id=f"dev-{manifest}",
                question=story,
                locale=dialogue["locale"],
                domain=dialogue["domain"],
                provisions=provisions,
                hits=hits,
                interview=steps,
                desired_outcome=dialogue["desired_outcome"],
                questions_left=questions_left,
            )
            try:
                generation = generate(request, completer)
            except OSError as error:
                turns.append(_with(base, model_called=True, error=str(error)))
                break
            verification = generation.verification
            proposed = (generation.response or {}).get("follow_up") is not None
            turn = _with(
                base,
                model_called=True,
                seconds=generation.seconds,
                outcome=verification.outcome,
                claims_kept=len(verification.claims),
                dropped=dict(sorted(verification.dropped.items())),
                cited=sorted(
                    {cite.provision_version_id for c in verification.claims for cite in c.citations}
                ),
                invalid=verification.invalid,
                follow_up_proposed=proposed,
                follow_up_dropped=verification.follow_up_dropped,
            )
            follow_up = verification.follow_up
            if follow_up is None:
                turns.append(turn)
                break
            answer = simulated_answer(dialogue, follow_up.text, follow_up.condition.quote)
            turns.append(
                _with(
                    turn,
                    follow_up_text=follow_up.text,
                    condition_provision=follow_up.condition.provision_version_id,
                    answer=answer,
                )
            )
            steps.append(
                {
                    "question": follow_up.text,
                    "condition": {
                        "provision_version_id": follow_up.condition.provision_version_id,
                        "quote": follow_up.condition.quote,
                    },
                    "answer": answer,
                }
            )
        results.append(
            DialogueResult(
                id=dialogue["id"],
                domain=dialogue["domain"],
                locale=dialogue["locale"],
                reviewed=dialogue["reviewed_by"] is not None,
                evidence_groups=dialogue["evidence_groups"],
                turns=turns,
            )
        )
    return DialogueRun(results, manifest, max_questions, vector_manifest_sha256, warmup_seconds)


def _covers(groups: list[list[str]], ids: Sequence[str]) -> bool:
    return all(set(group).intersection(ids) for group in groups)


def _with(turn: TurnResult, **changes: Any) -> TurnResult:
    return TurnResult(**(asdict(turn) | changes))


def summarize_dialogues(results: Sequence[DialogueResult]) -> dict[str, Any]:
    """Follow-up quality, retrieval gain, final answers and turn latency across dialogues."""
    turns = [turn for result in results for turn in result.turns]
    called = [turn for turn in turns if turn.model_called and turn.error is None]
    proposed = sum(turn.follow_up_proposed for turn in called)
    verified = [turn for turn in called if turn.follow_up_text is not None]
    drops = Counter(turn.follow_up_dropped for turn in called if turn.follow_up_dropped)
    # A spent budget is the runner's limit, not a bad question.
    judged = proposed - drops["budget_spent"]
    claims_kept = sum(turn.claims_kept for turn in called)
    claims_dropped = sum(sum(turn.dropped.values()) for turn in called)
    finals = [result.turns[-1] for result in results if result.turns]
    turn_seconds = sorted(turn.retrieval_seconds + (turn.seconds or 0.0) for turn in called)
    verified_rate = _rate(len(verified), judged)
    repeat_rate = _rate(drops["already_asked"], judged)
    return {
        "dialogues": len(results),
        "reviewed_dialogues": sum(result.reviewed for result in results),
        "turns": len(turns),
        "model_errors": sum(turn.error is not None for turn in turns),
        "invalid_replies": sum(turn.invalid is not None for turn in called),
        "follow_ups": {
            "proposed": proposed,
            "verified": len(verified),
            "verified_rate": verified_rate,
            "repeat_rate": repeat_rate,
            "dropped": dict(sorted(drops.items())),
            "answered_from_facts": sum(turn.answer != UNKNOWN_ANSWER for turn in verified),
        },
        "retrieval": {
            "covered_first_turn": sum(r.turns[0].covered for r in results if r.turns),
            "covered_last_turn": sum(r.turns[-1].covered for r in results if r.turns),
        },
        "final": {
            "outcomes": dict(sorted(Counter(turn.outcome or "error" for turn in finals).items())),
            "cites_expected": sum(
                _covers(result.evidence_groups, result.turns[-1].cited)
                for result in results
                if result.turns
            ),
            "mean_turns": round(len(turns) / len(results), 2) if results else None,
        },
        "claim_quote_pass_rate": _rate(claims_kept, claims_kept + claims_dropped),
        "turn_seconds": {
            "p50": _percentile(turn_seconds, 0.5),
            "p95": _percentile(turn_seconds, 0.95),
            "max": round(turn_seconds[-1], 3) if turn_seconds else None,
        },
        "gate": {
            "verified_rate_min": GATE_VERIFIED_RATE,
            "repeat_rate_max": GATE_REPEAT_RATE,
            "passed": verified_rate is not None
            and verified_rate >= GATE_VERIFIED_RATE
            and repeat_rate is not None
            and repeat_rate <= GATE_REPEAT_RATE,
        },
    }


def _rate(part: int, whole: int) -> float | None:
    return round(part / whole, 4) if whole else None


def _percentile(sorted_values: Sequence[float], fraction: float) -> float | None:
    """Nearest-rank percentile."""
    if not sorted_values:
        return None
    rank = max(1, math.ceil(fraction * len(sorted_values)))
    return round(sorted_values[rank - 1], 3)


def write_dialogue_report(
    output: Path, run: DialogueRun, lineage: dict[str, Any]
) -> dict[str, Any]:
    """Write ``report.json`` and ``turns.jsonl`` into a new directory; return the report."""
    report: dict[str, Any] = {
        "schema_version": DIALOGUE_REPORT_SCHEMA_VERSION,
        "lineage": lineage,
        "max_questions": run.max_questions,
        "warmup_seconds": run.warmup_seconds,
        "summary": summarize_dialogues(run.results),
    }
    if report["summary"]["reviewed_dialogues"] < report["summary"]["dialogues"]:
        report["warning"] = "some dialogues are unreviewed drafts; do not use for promotion"
    write_new_directory(
        output,
        {
            "report.json": json_line(report),
            "turns.jsonl": json_lines(
                asdict(turn) for result in run.results for turn in result.turns
            ),
        },
    )
    return report
