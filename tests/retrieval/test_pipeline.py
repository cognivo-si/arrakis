import ast
import json
from pathlib import Path
from typing import Any

import pytest

from huquqim_ml import cli
from huquqim_ml.analyze import analyze
from huquqim_ml.corpus import prepare_corpus
from huquqim_ml.corpus.release import release_index_text, write_corpus_release
from huquqim_ml.evaluation import evaluate
from huquqim_ml.evaluation.cases import EvalCase
from huquqim_ml.evaluation.dialogue import Dialogue, run_dialogues
from huquqim_ml.generate import Completion
from huquqim_ml.retrieval.release import build_indexes, load_corpus_retrieval, load_index
from tests.factories import article, snapshot


class AbstainingModel:
    model = "test-model"

    def complete(self, messages: list[dict[str, str]], schema: dict[str, Any]) -> Completion:
        if "ok" in schema["properties"]:
            return Completion('{"ok": true}')
        return Completion(
            json.dumps(
                {
                    "abstain": True,
                    "claims": [],
                    "follow_up_question": None,
                    "follow_up": None,
                    "risk_flags": [],
                }
            )
        )


def test_release_text_and_served_and_offline_rankings_match(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    corpus = tmp_path / "corpus"
    prepare_corpus(
        snapshot(
            article(
                1, "253", text="Ish haqi ish haqi. Ushbu matn qidiruv testlariga xizmat qiladi."
            ),
            article(
                2, "254", text="Ish haqi. Ushbu uzun matn faqat qidiruv sinovi uchun yozilgan."
            ),
        ),
        corpus,
    )
    adapted = load_corpus_retrieval(corpus)
    provision_id = "lexuz:-6257288:uz_latn:0:253"
    provision = adapted.provisions[provision_id]
    assert release_index_text(provision) == (
        "Synthetic metadata for the wage chapter 253-modda "
        "Ish haqi ish haqi. Ushbu matn qidiruv testlariga xizmat qiladi."
    )

    release = tmp_path / "release"
    write_corpus_release(release, "test-release", adapted.provisions.values())
    packaged = tmp_path / "packaged"
    build_indexes(release, packaged)
    served = load_index(packaged, "test-release", "related")
    assert served.search("synthetic") == adapted.index.search("synthetic")

    question = "Ish haqi qachon?"
    result = analyze(
        served,
        {
            "request_id": "test",
            "release_id": served.release_id,
            "question": question,
            "locale": "uz_latn",
            "facts": [],
            "top_k": 2,
        },
    )
    ids = [row["provision_version_id"] for row in result["candidates"]]
    assert len(ids) == 2 and ids[0] == provision_id
    case = EvalCase(
        id="case",
        question=question,
        locale="uz_latn",
        domain="wages",
        evidence_groups=[[provision_id]],
        expected_outcome="answer",
        reviewed_by=None,
    )
    assert evaluate(corpus, [case], top_k=2).results[0].retrieved == ids
    dialogue = Dialogue(
        id="dialogue",
        split="dev",
        locale="uz_latn",
        domain="wages",
        story=question,
        desired_outcome=None,
        facts=[],
        evidence_groups=[[provision_id]],
        reviewed_by=None,
    )
    fake = AbstainingModel()
    assert run_dialogues(corpus, [dialogue], fake, top_k=2).results[0].turns[0].retrieved == ids

    monkeypatch.setattr(cli, "ChatClient", lambda *args, **kwargs: fake)
    cli.main(["ask", str(corpus), question, "--top-k", "2"])
    output = json.loads(capsys.readouterr().out)
    assert output["passages"] == [adapted.provisions[pid]["article_locator"] for pid in ids]


def test_production_calls_rankers_through_the_pipeline() -> None:
    package = Path(__file__).parents[2] / "src" / "huquqim_ml"
    expected = package / "retrieval" / "pipeline.py"
    for path in package.rglob("*.py"):
        if path == expected:
            continue
        calls = (
            node.func
            for node in ast.walk(ast.parse(path.read_text()))
            if isinstance(node, ast.Call)
        )
        direct = [
            call.lineno
            for call in calls
            if (isinstance(call, ast.Name) and call.id in {"search_ranked", "rerank"})
            or (isinstance(call, ast.Attribute) and call.attr in {"search_ranked", "rerank"})
        ]
        assert not direct, f"{path.relative_to(package)} calls the low-level rankers at {direct}"


def test_reranker_receives_original_question_with_expansion() -> None:
    from huquqim_ml.retrieval.bm25 import Bm25Index
    from huquqim_ml.retrieval.pipeline import Retriever

    class RecordingReranker:
        question = ""

        def scores(self, question: str, texts: list[str]) -> list[float]:
            self.question = question
            return [1.0] * len(texts)

    reranker = RecordingReranker()
    query = "maosh"
    index = Bm25Index({"p1": "maosh ish haqi"})
    provisions = {"p1": {"source_text": "Ish haqi", "act_title": "Law", "article_locator": "1"}}
    assert Retriever(index, reranker=reranker, expansion=True, provisions=provisions).search(
        query, top_k=1
    )
    assert reranker.question == query


def test_glossary_matches_everyday_spellings_without_apostrophes() -> None:
    from huquqim_ml.retrieval.glossary import expand_query

    assert "o'g'rilik" in expand_query("telefonimni kimdir ogirlab ketdi")
    assert "ish haqi" in expand_query("ishxonadan oyligimni ololmadim")
    assert expand_query("boshim ogriyapti") == "boshim ogriyapti"


def test_glossary_maps_breaking_someones_property_but_not_a_screen_that_broke() -> None:
    from huquqim_ml.retrieval.glossary import expand_query

    assert "qasddan nobud qilish" in expand_query("kimdir moshinamni oynasini sindirib ketdi")
    assert "qasddan nobud qilish" not in expand_query("telefonim ekrani sindi")
