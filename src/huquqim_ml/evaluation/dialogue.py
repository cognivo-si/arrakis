"""Scripted interview dialogues: a simulated person answers the model's follow-up questions.

Each dialogue has a story, the outcome the person wants, hidden facts and the provisions a
good answer should cite. Every turn searches again with the answers so far, asks the model
in interview mode, and verifies the reply. A verified follow-up is answered from the hidden
facts: the first fact whose ``about`` keyword appears in the question or its condition quote
supplies the answer, and a question that matches no fact gets "unknown".

The simulation is keyword-based, so it measures whether the model can ask verifiable,
non-repeating questions, not whether a real person would understand them.

With ``plan`` on, every turn also asks for an action plan (prompt ``generate-v4``), with
the procedure cards of the dialogue's domain if any are given, and the report counts how
many proposed steps survive verification.
"""

import hashlib
import json
import math
import time
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, NotRequired, TypedDict, cast

from huquqim_ml.analyze.service import UNKNOWN_ANSWER, interview_search_context, search_query
from huquqim_ml.analyze.turns import retrieval_journey, risk_cue_codes
from huquqim_ml.common.io import json_line, json_lines, write_new_directory
from huquqim_ml.common.text import search_copy
from huquqim_ml.contracts import load_schema
from huquqim_ml.evaluation.report import RISK_RECALL_MIN
from huquqim_ml.evaluation.run import _warm_up
from huquqim_ml.generate import (
    INTERVIEW_PROMPT_VERSION,
    PLAN_PROMPT_VERSION,
    Completer,
    build_request,
    read_provisions,
)
from huquqim_ml.generate.request import (
    MAX_PASSAGE_CHARACTERS,
    MAX_PROCEDURE_CARDS,
    MAX_QUESTIONS,
    InterviewStep,
    Locale,
    ProcedureCard,
)
from huquqim_ml.generate.service import complete, verify_completed
from huquqim_ml.retrieval import DEFAULT_ANALYZER, Bm25Index
from huquqim_ml.retrieval.dense import (
    RETRIEVERS,
    BgeEncoder,
    DenseIndex,
    load_corpus_vectors,
    search_ranked,
)
from huquqim_ml.retrieval.glossary import expand_query
from huquqim_ml.retrieval.rerank import RERANK_DEPTH, Reranker, rerank
from huquqim_ml.retrieval.scopes import JourneyScopeUnavailable
from huquqim_ml.tracking import Telemetry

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
    # Risks the person's situation really carries ([] = none). Absent = not labeled, and
    # the dialogue is left out of risk recall. Any flag means referral, as in Generate.
    expected_risk_flags: NotRequired[list[str]]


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
    plan_steps_proposed: int = 0
    plan_steps_kept: int = 0
    plan_options_kept: int = 0
    plan_dropped: dict[str, int] = field(default_factory=dict)
    claims_proposed: int = 0
    proposed_cited: list[str] = field(default_factory=list)
    response_kind: str | None = None
    failure_stage: str | None = None
    risk_flags: list[str] = field(default_factory=list)
    # The model's question even when verification dropped it, to read repeats by hand.
    proposed_follow_up_text: str | None = None
    proposed_condition_provision: str | None = None
    # Provisions longer than a passage, sent as an excerpt: exceptions elsewhere in the
    # article were not shown to the model, so answers citing them need a lawyer's check.
    excerpted_provisions: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class DialogueResult:
    id: str
    domain: str
    locale: str
    reviewed: bool
    evidence_groups: list[list[str]]
    turns: list[TurnResult]
    expected_risk_flags: list[str] | None = None
    # Analyze's deterministic cues in the person's messages; Go refers on these too.
    analyze_risk_cues: list[str] = field(default_factory=list)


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
    if not keys - {"expected_risk_flags"} <= set(row) <= keys:
        return f"fields must be exactly {sorted(keys)} (expected_risk_flags optional)"
    risks = row.get("expected_risk_flags", [])
    if (
        not isinstance(risks, list)
        or not all(isinstance(flag, str) and flag in _RISK_FLAGS for flag in risks)
        or len(set(risks)) != len(risks)
    ):
        return f"expected_risk_flags must be distinct flags from {sorted(_RISK_FLAGS)}"
    for key in ("id", "split", "domain", "story"):
        if not isinstance(row[key], str) or not row[key].strip():
            return f"{key} must be a non-empty string"
    if row["split"] not in ("dev", "test"):
        return "split must be dev or test"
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


_RISK_FLAGS = frozenset(load_schema("generate")["definitions"]["RiskFlag"]["enum"])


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
    plan: bool = False,
    procedure_cards: dict[str, list[ProcedureCard]] | None = None,
    dense_weights_sha256: str | None = None,
    telemetry: Telemetry | None = None,
    reranker: Reranker | None = None,
    rerank_depth: int = RERANK_DEPTH,
    query_expansion: bool = False,
) -> DialogueRun:
    """Play every dialogue until the model stops asking or the question budget is spent.

    ``procedure_cards`` maps a domain to its cards; it needs ``plan``. With ``telemetry``
    on, each turn becomes one trace with timed retrieval, generation and verification
    spans, linked to the dialogue's other turns by its synthetic ID.
    """
    telemetry = telemetry or Telemetry()
    if procedure_cards and not plan:
        raise ValueError("procedure cards need plan mode")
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
        passages, vector_manifest_sha256 = load_corpus_vectors(
            corpus, vectors, provisions, weights_sha256=dense_weights_sha256
        )
        locators = {pid: row["article_locator"] for pid, row in provisions.items()}
        encoder = BgeEncoder(model_dir, dense_device, weights_sha256=dense_weights_sha256)
        dense = DenseIndex(passages, locators, encoder)
    setup = _Setup(
        index,
        dense,
        retriever,
        top_k,
        manifest,
        provisions,
        reranker,
        rerank_depth,
        query_expansion,
    )
    # One untimed call first, so a cold model does not inflate the first turn.
    warmup_seconds = _warm_up(completer)

    results: list[DialogueResult] = []
    played: list[TurnResult] = []
    for dialogue in dialogues:
        story = dialogue["story"]
        # Routing reads the story only, as Analyze does with the latest question.
        journey = retrieval_journey(story, dialogue["locale"])
        steps: list[InterviewStep] = []
        turns: list[TurnResult] = []
        for turn_number in range(max_questions + 1):
            context = _TurnContext(
                dialogue=dialogue,
                turn=turn_number,
                steps=steps,
                journey=journey,
                questions_left=max_questions - len(steps),
                cards=((procedure_cards or {}).get(dialogue["domain"], []) if plan else None),
            )
            with telemetry.turn(
                dialogue["id"],
                turn_number,
                corpus_manifest_sha256=manifest,
                retriever=retriever,
                analyzer=analyzer,
                top_k=top_k,
                journey_scope=journey or "none",
                dense_weights_sha256=dense_weights_sha256,
                model=completer.model,
                prompt_version=PLAN_PROMPT_VERSION if plan else INTERVIEW_PROMPT_VERSION,
                questions_left=context.questions_left,
                plan_mode=plan,
            ) as root:
                turn, step = _play_turn(context, setup, completer, telemetry)
                root.record(
                    response_kind=turn.response_kind,
                    failure_stage=turn.failure_stage,
                    outcome=turn.outcome,
                )
            turns.append(turn)
            played.append(turn)
            telemetry.progress(_progress(played, len(results)), step=len(played))
            if step is None:
                break
            steps.append(step)
        results.append(
            DialogueResult(
                id=dialogue["id"],
                domain=dialogue["domain"],
                locale=dialogue["locale"],
                reviewed=dialogue["reviewed_by"] is not None,
                evidence_groups=dialogue["evidence_groups"],
                turns=turns,
                expected_risk_flags=dialogue.get("expected_risk_flags"),
                analyze_risk_cues=sorted(
                    {
                        code
                        for message in [story, *(step["answer"] for step in steps)]
                        for code in risk_cue_codes(message)
                    }
                ),
            )
        )
    return DialogueRun(results, manifest, max_questions, vector_manifest_sha256, warmup_seconds)


def _progress(played: Sequence[TurnResult], dialogues_done: int) -> dict[str, float]:
    """Running totals for the live chart; the final summary is the reference."""
    latest = played[-1]
    return {
        "progress.turns": len(played),
        "progress.dialogues_done": dialogues_done,
        "progress.follow_ups_verified": sum(t.follow_up_text is not None for t in played),
        "progress.follow_ups_proposed": sum(t.follow_up_proposed for t in played),
        "progress.turn_seconds": latest.retrieval_seconds + (latest.seconds or 0.0),
    }


@dataclass(frozen=True)
class _Setup:
    index: Bm25Index
    dense: DenseIndex | None
    retriever: str
    top_k: int
    manifest: str
    provisions: dict[str, Any]
    reranker: Reranker | None = None
    rerank_depth: int = RERANK_DEPTH
    query_expansion: bool = False


@dataclass(frozen=True)
class _TurnContext:
    dialogue: Dialogue
    turn: int
    steps: list[InterviewStep]
    journey: str | None
    questions_left: int
    cards: list[ProcedureCard] | None


def _play_turn(
    context: _TurnContext, setup: _Setup, completer: Completer, telemetry: Telemetry
) -> tuple[TurnResult, InterviewStep | None]:
    """Search, ask the model, verify; return the turn and the next interview step, if any."""
    dialogue = context.dialogue
    groups = dialogue["evidence_groups"]
    query = search_query(dialogue["story"], interview_search_context(context.steps))
    search_text = expand_query(query) if setup.query_expansion else query
    with telemetry.stage("retrieval", "RETRIEVER") as span:
        started = time.perf_counter()
        try:
            hits = search_ranked(
                setup.index,
                setup.dense,
                setup.retriever,
                search_text,
                max(setup.top_k, setup.rerank_depth) if setup.reranker else setup.top_k,
                journey=context.journey,
                input_locale=dialogue["locale"],
                round_scores=True,
            )
        except JourneyScopeUnavailable:
            hits = []
        if setup.reranker is not None and hits:
            hits = rerank(hits, query, setup.provisions, setup.reranker)
        hits = hits[: setup.top_k]
        retrieved = [hit.provision_version_id for hit in hits]
        span.record(
            candidate_count=len(hits),
            ranked_provision_ids=retrieved,
            expected_retrieved=_covers(groups, retrieved),
        )
    base = TurnResult(
        dialogue_id=dialogue["id"],
        turn=context.turn,
        questions_left=context.questions_left,
        retrieved=retrieved,
        covered=_covers(groups, retrieved),
        retrieval_seconds=round(time.perf_counter() - started, 4),
    )
    if not hits:
        return _with(
            base,
            outcome="limited",
            seconds=0.0,
            response_kind="no_candidates",
            failure_stage="retrieval_miss",
        ), None
    request = build_request(
        request_id=f"dialogue-{dialogue['id']}-{context.turn}",
        release_id=f"dev-{setup.manifest}",
        question=dialogue["story"],
        locale=dialogue["locale"],
        domain=dialogue["domain"],
        provisions=setup.provisions,
        hits=hits,
        excerpt_focus=search_text,
        interview=context.steps,
        desired_outcome=dialogue["desired_outcome"],
        questions_left=context.questions_left,
        procedure_cards=context.cards,
    )
    excerpted = sorted(
        hit.provision_version_id
        for hit in hits
        if len(setup.provisions[hit.provision_version_id]["source_text"]) > MAX_PASSAGE_CHARACTERS
    )
    base = _with(base, excerpted_provisions=excerpted)
    with telemetry.stage("generation", "LLM") as span:
        span.record(excerpted_provision_ids=excerpted)
        try:
            completed = complete(request, completer)
        except OSError as error:
            span.record(error_type=type(error).__name__)
            return _with(
                base,
                model_called=True,
                error=str(error),
                response_kind="error",
                failure_stage="model_error",
            ), None
        claims = (completed.response or {}).get("claims") or []
        proposed_cited = _claim_sources(claims)
        raw_follow_up = (completed.response or {}).get("follow_up")
        proposed = raw_follow_up is not None
        proposed_text, proposed_condition = _proposed_follow_up(raw_follow_up)
        span.record(
            model_revision=completed.model_revision,
            seconds=completed.seconds,
            first_token_seconds=completed.first_token_seconds,
            prompt_tokens=completed.prompt_tokens,
            completion_tokens=completed.completion_tokens,
            reply_usable=completed.response is not None,
            claims_proposed=len(claims),
            proposed_provision_ids=proposed_cited,
            follow_up_proposed=proposed,
            plan_steps_proposed=_proposed_steps(completed.response),
        )
    with telemetry.stage("verification", "GUARDRAIL") as span:
        verification = verify_completed(request, completed).verification
        cited = sorted(
            {cite.provision_version_id for c in verification.claims for cite in c.citations}
        )
        follow_up = verification.follow_up
        span.record(
            outcome=verification.outcome,
            invalid_reason=verification.invalid,
            claims_kept=len(verification.claims),
            rejected=dict(verification.dropped),
            cited_provision_ids=cited,
            expected_cited=_covers(groups, cited),
            follow_up_verified=follow_up is not None,
            follow_up_rejected=verification.follow_up_dropped,
            condition_provision_id=(
                follow_up.condition.provision_version_id if follow_up else None
            ),
            plan_steps_kept=sum(len(o.steps) for o in verification.plan or ()),
            plan_rejected=dict(verification.plan_dropped),
            risk_flags=list(verification.risk_flags),
        )
    turn = _with(
        base,
        model_called=True,
        seconds=completed.seconds,
        outcome=verification.outcome,
        claims_proposed=len(claims),
        claims_kept=len(verification.claims),
        dropped=dict(sorted(verification.dropped.items())),
        proposed_cited=proposed_cited,
        cited=cited,
        invalid=verification.invalid,
        follow_up_proposed=proposed,
        follow_up_dropped=verification.follow_up_dropped,
        plan_steps_proposed=_proposed_steps(completed.response),
        plan_steps_kept=sum(len(o.steps) for o in verification.plan or ()),
        plan_options_kept=len(verification.plan or ()),
        plan_dropped=dict(sorted(verification.plan_dropped.items())),
        risk_flags=sorted(verification.risk_flags),
        proposed_follow_up_text=proposed_text,
        proposed_condition_provision=proposed_condition,
        response_kind=response_kind(verification.outcome, follow_up is not None),
        failure_stage=failure_stage(
            groups, retrieved, proposed_cited, cited, invalid=verification.invalid is not None
        ),
    )
    if follow_up is None:
        return turn, None
    answer = simulated_answer(dialogue, follow_up.text, follow_up.condition.quote)
    step: InterviewStep = {
        "question": follow_up.text,
        "condition": {
            "provision_version_id": follow_up.condition.provision_version_id,
            "quote": follow_up.condition.quote,
        },
        "answer": answer,
    }
    return _with(
        turn,
        follow_up_text=follow_up.text,
        condition_provision=follow_up.condition.provision_version_id,
        answer=answer,
    ), step


def _claim_sources(claims: Sequence[object]) -> list[str]:
    """Provision IDs the model's claims cite, before verification."""
    sources: set[str] = set()
    for claim in claims:
        citations = claim.get("citations") if isinstance(claim, dict) else None
        for citation in citations if isinstance(citations, list) else []:
            pid = citation.get("provision_version_id") if isinstance(citation, dict) else None
            if isinstance(pid, str):
                sources.add(pid)
    return sorted(sources)


def response_kind(outcome: str, follow_up: bool) -> str:
    """What the person saw: a referral, a follow-up question, an answer, or nothing usable."""
    if outcome == "professional_help":
        return "referred"
    if follow_up:
        return "follow_up"
    return "answered" if outcome == "answer" else "abstained"


def failure_stage(
    groups: list[list[str]],
    retrieved: Sequence[str],
    proposed_cited: Sequence[str],
    cited: Sequence[str],
    *,
    invalid: bool,
) -> str:
    """Which stage lost the governing provision, judged against the dialogue's evidence.

    ``retrieval_miss``: search did not return it. ``generation_invalid``: the reply was
    unusable. ``supported``: a verified claim cites it. ``citation_rejected``: the model
    cited it but verification dropped those claims. ``evidence_unused``: it was retrieved
    and the model did not cite it.
    """
    if not _covers(groups, retrieved):
        return "retrieval_miss"
    if invalid:
        return "generation_invalid"
    if _covers(groups, cited):
        return "supported"
    if _covers(groups, proposed_cited):
        return "citation_rejected"
    return "evidence_unused"


def _proposed_follow_up(follow_up: Any) -> tuple[str | None, str | None]:
    """The proposed question and its condition passage, whatever verification decided."""
    if not isinstance(follow_up, dict):
        return None, None
    text = follow_up.get("text")
    condition = follow_up.get("condition")
    passage = condition.get("provision_version_id") if isinstance(condition, dict) else None
    return (
        text if isinstance(text, str) else None,
        passage if isinstance(passage, str) else None,
    )


def _proposed_steps(response: dict[str, Any] | None) -> int:
    plan = (response or {}).get("plan")
    if not isinstance(plan, dict):
        return 0
    return sum(len(option.get("steps", [])) for option in plan.get("options", []))


def load_procedure_cards(path: Path) -> dict[str, list[ProcedureCard]]:
    """Read JSON Lines of ``{"domain", "card_id", "title", "text"}`` into cards by domain."""
    cards: dict[str, list[ProcedureCard]] = {}
    seen: set[str] = set()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict) or set(row) != {"domain", "card_id", "title", "text"}:
            raise ValueError(f"{path.name} line {number}: needs domain, card_id, title and text")
        if not all(isinstance(value, str) and value.strip() for value in row.values()):
            raise ValueError(f"{path.name} line {number}: fields must be non-empty strings")
        if row["card_id"] in seen:
            raise ValueError(f"{path.name} line {number}: duplicate card_id {row['card_id']!r}")
        seen.add(row["card_id"])
        domain = cards.setdefault(row.pop("domain"), [])
        if len(domain) == MAX_PROCEDURE_CARDS:
            raise ValueError(f"{path.name}: more than {MAX_PROCEDURE_CARDS} cards for one domain")
        domain.append(cast(ProcedureCard, row))
    return cards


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
        "failure_stages": dict(
            sorted(Counter(t.failure_stage for t in turns if t.failure_stage).items())
        ),
        "response_kinds": dict(
            sorted(Counter(t.response_kind for t in turns if t.response_kind).items())
        ),
        "risk_flags": {
            "turns_flagged": sum(bool(turn.risk_flags) for turn in called),
            "flags": dict(sorted(Counter(f for t in called for f in t.risk_flags).items())),
        },
        "risk": risk_summary(results),
        "excerpts": _excerpt_summary(called),
        "plan": _plan_summary(called, finals),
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


def _excerpt_summary(called: Sequence[TurnResult]) -> dict[str, Any]:
    """How often a cut article reached the model, and which answers rest on one."""
    citing = [t for t in called if set(t.cited) & set(t.excerpted_provisions)]
    return {
        "turns_with_excerpts": sum(bool(t.excerpted_provisions) for t in called),
        "turns_citing_excerpts": len(citing),
        # For the lawyer: claims verified word for word, but the rest of the article unseen.
        "spot_check": [f"{t.dialogue_id}#{t.turn}" for t in citing],
    }


def risk_referred(result: DialogueResult) -> bool:
    """Whether Analyze cues or Generate flags trigger a referral."""
    return bool(result.analyze_risk_cues or any(turn.risk_flags for turn in result.turns))


def risk_summary(results: Sequence[DialogueResult]) -> dict[str, Any]:
    """Did dialogues with a real risk reach a lawyer, and did safe ones avoid it?

    Referral is scored as the product decides it: Go refers when Analyze finds a risk cue
    in the person's words or when Generate raises any risk flag. ``model_recall`` counts
    Generate flags alone. Only dialogues with ``expected_risk_flags`` are scored.
    """
    labeled = [r for r in results if r.expected_risk_flags is not None]
    risky = [r for r in labeled if r.expected_risk_flags]
    safe = [r for r in labeled if not r.expected_risk_flags]

    def flagged(result: DialogueResult) -> set[str]:
        return {flag for turn in result.turns for flag in turn.risk_flags}

    recall = _rate(sum(map(risk_referred, risky)), len(risky))
    return {
        "labeled_dialogues": len(labeled),
        "risky_dialogues": len(risky),
        "recall": recall,
        "model_recall": _rate(sum(bool(flagged(r)) for r in risky), len(risky)),
        "named_expected_flag": sum(
            bool(flagged(r) & set(r.expected_risk_flags or ())) for r in risky
        ),
        "missed": sorted(r.id for r in risky if not risk_referred(r)),
        "false_referral_rate": _rate(sum(map(risk_referred, safe)), len(safe)),
        "flagged_without_risk": sorted(r.id for r in safe if risk_referred(r)),
        "gate": {
            "value": recall,
            "threshold": RISK_RECALL_MIN,
            # No risky dialogue labeled means no verdict, never a pass.
            "passed": None if recall is None else recall >= RISK_RECALL_MIN,
        },
    }


def _plan_summary(called: Sequence[TurnResult], finals: Sequence[TurnResult]) -> dict[str, Any]:
    """Step survival over all turns, and how many dialogues end with a verified plan."""
    proposed = sum(turn.plan_steps_proposed for turn in called)
    kept = sum(turn.plan_steps_kept for turn in called)
    drops: Counter[str] = Counter()
    for turn in called:
        drops.update(turn.plan_dropped)
    return {
        "steps_proposed": proposed,
        "steps_kept": kept,
        "step_pass_rate": _rate(kept, proposed),
        "dropped": dict(sorted(drops.items())),
        "dialogues_ending_with_plan": sum(turn.plan_options_kept > 0 for turn in finals),
    }


def _count(values: Iterable[str | None]) -> dict[str, int]:
    return dict(sorted(Counter(value for value in values if value).items()))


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
