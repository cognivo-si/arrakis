import json
import math
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft7Validator

from huquqim_ml.analyze import analyze, interview_search_context, search_query
from huquqim_ml.cli import main
from huquqim_ml.contracts import definition
from huquqim_ml.corpus import prepare_corpus
from huquqim_ml.retrieval import Bm25Index
from huquqim_ml.retrieval.release import ReleaseIndex
from tests.factories import article, snapshot

MANIFEST = "a" * 64
REQUEST: dict[str, Any] = {
    "request_id": "test-request",
    "release_id": f"dev-{MANIFEST}",
    "question": "haq",
    "locale": "uz_latn",
    "facts": [],
}


def test_cli_analyze_ranks_a_verified_corpus(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    corpus = tmp_path / "corpus"
    prepare_corpus(snapshot(article(10, "153"), article(11, "154")), corpus)
    release = "dev-" + sha256((corpus / "manifest.json").read_bytes()).hexdigest()
    request_file = tmp_path / "request.json"
    request_file.write_text(json.dumps({**REQUEST, "release_id": release, "question": "153 haq"}))

    main(["analyze", str(corpus), str(request_file), "--analyzer", "suffix"])

    result = json.loads(capsys.readouterr().out)
    Draft7Validator(definition("analyze", "AnalyzeResponse")).validate(result)
    assert (result["release_id"], result["request_id"]) == (release, REQUEST["request_id"])
    assert result["retrieval_revision"] == "release-bm25-v2-suffix-query-v4"
    first, second = result["candidates"]
    assert first["provision_version_id"] == "lexuz:-6257288:uz_latn:0:153"
    assert second["provision_version_id"] == "lexuz:-6257288:uz_latn:0:154"
    assert math.isfinite(first["score"]) and first["score"] > second["score"] > 0


@pytest.mark.parametrize(("options", "count"), [({}, 10), ({"top_k": 2.0}, 2), ({"top_k": 20}, 20)])
def test_tied_candidates_follow_id_order_and_request_limit(
    options: dict[str, Any], count: int
) -> None:
    ids = [f"p{i:02}" for i in range(21)]
    index = Bm25Index(dict.fromkeys(reversed(ids), "haq"), corpus_manifest_sha256=MANIFEST)
    result = analyze(index, REQUEST | options)
    assert [candidate["provision_version_id"] for candidate in result["candidates"]] == ids[:count]


def test_no_match_ignores_history_for_retrieval() -> None:
    index = Bm25Index({"p1": "ijara"}, corpus_manifest_sha256=MANIFEST)
    result = analyze(index, REQUEST | {"history": [{"role": "user", "text": "ijara"}]})
    assert result["candidates"] == []
    assert (result["journey"], result["domain"], result["mentions"]) == ("other", "other", [])


def test_analyze_classifies_the_question_even_without_candidates() -> None:
    index = Bm25Index({"lexuz:-4704:uz_latn:0:13": "ijara"}, corpus_manifest_sha256=MANIFEST)
    request = REQUEST | {
        "question": "Телефон сломался. Как написать продавцу?",
        "locale": "uz_latn",
    }
    result = analyze(index, request)
    Draft7Validator(definition("analyze", "AnalyzeResponse")).validate(result)
    assert (result["journey"], result["domain"]) == ("purchase", "purchase")
    assert result["candidates"] == []


@pytest.mark.parametrize("manifest", [None, "b" * 64])
def test_analyze_rejects_an_unavailable_release(manifest: str | None) -> None:
    index = Bm25Index({"p1": "haq"}, corpus_manifest_sha256=manifest)
    with pytest.raises(ValueError, match="RELEASE_UNAVAILABLE"):
        analyze(index, REQUEST)


@pytest.mark.parametrize("invalid", [{"top_k": 21}, {"top_k": True}, {"question": "  "}])
def test_analyze_rejects_invalid_requests(invalid: dict[str, Any]) -> None:
    index = Bm25Index({"p1": "haq"}, corpus_manifest_sha256=MANIFEST)
    with pytest.raises(ValueError, match="invalid AnalyzeRequest"):
        analyze(index, REQUEST | invalid)


@pytest.mark.parametrize("packaged", [False, True])
def test_analyze_scopes_only_for_a_detected_journey(packaged: bool) -> None:
    wage = "lexuz:-6257288:uz_latn:0:253"
    purchase = "lexuz:-4704:uz_latn:0:13"
    ranker = Bm25Index(
        {wage: "ish haqi telefon", purchase: "ish haqi ish haqi telefon telefon"},
        corpus_manifest_sha256=MANIFEST,
    )
    index: Bm25Index | ReleaseIndex = (
        ReleaseIndex("fixture-release", ranker.revision, ranker) if packaged else ranker
    )
    request = REQUEST | {"release_id": "fixture-release"} if packaged else REQUEST
    question = "Ish haqi telefon"
    assert ranker.search(question, 1)[0].provision_version_id == purchase

    scoped = analyze(index, request | {"question": question, "top_k": 1})
    assert scoped["journey"] == "wages"
    assert [hit["provision_version_id"] for hit in scoped["candidates"]] == [wage]
    Draft7Validator(definition("analyze", "AnalyzeResponse")).validate(scoped)

    fallback = analyze(index, request | {"question": "Telefon hujjati", "top_k": 1})
    assert fallback["journey"] == "other"
    assert [hit["provision_version_id"] for hit in fallback["candidates"]] == [purchase]


def test_analyze_scopes_purchase_with_the_same_response_journey() -> None:
    wage = "lexuz:-6257288:uz_latn:0:253"
    purchase = "lexuz:-4704:uz_latn:0:13"
    question = "Telefonni oldim, endi nima qilay?"
    index = Bm25Index({wage: question, purchase: "telefonni"}, corpus_manifest_sha256=MANIFEST)
    assert index.search(question, 1)[0].provision_version_id == wage

    result = analyze(index, REQUEST | {"question": question, "top_k": 1})

    assert result["journey"] == "purchase"
    assert [hit["provision_version_id"] for hit in result["candidates"]] == [purchase]
    Draft7Validator(definition("analyze", "AnalyzeResponse")).validate(result)


def test_analyze_searches_the_full_corpus_for_mixed_turns() -> None:
    question = "Do'konda ishlayman, oylik bermayapti, telefon sotib oldim."
    wage = "lexuz:-6257288:uz_latn:0:253"
    purchase = "lexuz:-4704:uz_latn:0:13"
    index = Bm25Index({wage: question, purchase: "do'konda"}, corpus_manifest_sha256=MANIFEST)
    expected = [hit.provision_version_id for hit in index.search(question, 10)]
    assert expected == [wage, purchase]

    result = analyze(index, REQUEST | {"question": question})

    assert result["journey"] == "other"
    assert [hit["provision_version_id"] for hit in result["candidates"]] == expected


@pytest.mark.parametrize(
    ("question", "scope"),
    [
        ("Do'kondan telefon oldim, ishlamay qoldi.", "purchase"),
        ("Kichik do'konim bor… maoshini kechiktirdim", "wages"),
        ("Do'konda ishlayman, oylik bermayapti.", "wages"),
        ("Do'konda ishlayman, oylik bermayapti, telefon sotib oldim.", None),
    ],
)
def test_analyze_returns_the_scope_passed_to_search(question: str, scope: str | None) -> None:
    class RecordingIndex(Bm25Index):
        scopes: list[str | None]

        def search(self, query: str, top_k: int = 8, **kwargs: Any) -> Any:
            self.scopes.append(kwargs["journey"])
            return super().search(query, top_k, **kwargs)

    index = RecordingIndex(
        {"lexuz:-6257288:uz_latn:0:253": question, "lexuz:-4704:uz_latn:0:13": question},
        corpus_manifest_sha256=MANIFEST,
    )
    index.scopes = []

    result = analyze(index, REQUEST | {"question": question})

    assert index.scopes == [scope]
    assert result["journey"] == (scope or "other")
    Draft7Validator(definition("analyze", "AnalyzeResponse")).validate(result)


def test_analyze_keeps_detected_journey_when_act_is_absent() -> None:
    index = Bm25Index({"lexuz:-4704:uz_latn:0:13": "ish haqi"}, corpus_manifest_sha256=MANIFEST)

    result = analyze(index, REQUEST | {"question": "Ish haqi"})

    assert result["release_id"] == REQUEST["release_id"]
    assert result["journey"] == "wages"
    assert result["candidates"] == []


def test_search_context_widens_ranking_but_not_labels() -> None:
    index = Bm25Index({"p1": "ijara shartnoma", "p2": "boshqa"}, corpus_manifest_sha256=MANIFEST)
    question = REQUEST | {"question": "Endi nima qilay?"}

    plain = analyze(index, question)
    widened = analyze(index, question | {"search_context": "Ijara shartnoma muddati tugadi."})

    assert plain["candidates"] == []
    assert [hit["provision_version_id"] for hit in widened["candidates"]] == ["p1"]
    labels = ("journey", "domain", "mentions")
    assert [widened[key] for key in labels] == [plain[key] for key in labels]
    Draft7Validator(definition("analyze", "AnalyzeResponse")).validate(widened)


def test_search_context_does_not_switch_the_routed_journey() -> None:
    wage = "lexuz:-6257288:uz_latn:0:253"
    purchase = "lexuz:-4704:uz_latn:0:13"
    index = Bm25Index(
        {wage: "ish haqi ish haqi", purchase: "telefonni"}, corpus_manifest_sha256=MANIFEST
    )
    request = REQUEST | {"question": "Telefonni oldim, endi nima qilay?"}
    query = search_query(request["question"], "Ish haqi bermayapti.")
    assert index.search(query, 1)[0].provision_version_id == wage

    result = analyze(index, request | {"search_context": "Ish haqi bermayapti."})

    assert result["journey"] == analyze(index, request)["journey"]
    assert [hit["provision_version_id"] for hit in result["candidates"]] == [purchase]


@pytest.mark.parametrize("context", ["", "   ", "x" * 4001])
def test_analyze_rejects_a_blank_or_long_search_context(context: str) -> None:
    index = Bm25Index({"p1": "haq"}, corpus_manifest_sha256=MANIFEST)
    with pytest.raises(ValueError, match="invalid AnalyzeRequest"):
        analyze(index, REQUEST | {"search_context": context})


def test_interview_search_context_keeps_answered_steps_only() -> None:
    steps = [
        {"question": "Do'kondanmi? ", "answer": "ha"},
        {"question": "Chek bormi?", "answer": "unknown"},
        {"question": "Necha kun oldin?", "answer": " 20 kun "},
    ]

    context = interview_search_context(steps)

    assert context == "Do'kondanmi? ha\nNecha kun oldin? 20 kun"
    story = "Telefon buzildi. Pulimni qaytaradimi?"
    assert search_query(story, context) == f"{story}\n{context}"
    assert search_query(story, None) == story


def test_interview_search_context_is_none_when_empty_and_capped_when_long() -> None:
    assert interview_search_context([]) is None
    assert interview_search_context([{"question": "?", "answer": "unknown"}]) is None
    long = interview_search_context([{"question": "x" * 3000, "answer": "y" * 3000}])
    assert long is not None and len(long) == 4000


def test_an_interview_turn_keeps_the_story_route_despite_a_short_answer() -> None:
    wage = "lexuz:-6257288:uz_latn:0:253"
    purchase = "lexuz:-4704:uz_latn:0:13"
    index = Bm25Index({wage: "ha kun", purchase: "telefonni"}, corpus_manifest_sha256=MANIFEST)
    steps = [{"question": "Necha kun oldin?", "answer": "ha, 20 kun"}]
    story = "Telefonni oldim, endi nima qilay?"

    by_answer = analyze(index, REQUEST | {"question": "ha, 20 kun", "top_k": 1})
    by_story = analyze(
        index,
        REQUEST
        | {"question": story, "search_context": interview_search_context(steps), "top_k": 1},
    )

    assert [hit["provision_version_id"] for hit in by_answer["candidates"]] == [wage]
    assert [hit["provision_version_id"] for hit in by_story["candidates"]] == [purchase]
