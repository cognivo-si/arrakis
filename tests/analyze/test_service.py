import json
import math
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft7Validator

from huquqim_ml.analyze import analyze
from huquqim_ml.cli import main
from huquqim_ml.contracts import definition
from huquqim_ml.corpus import prepare_corpus
from huquqim_ml.retrieval import Bm25Index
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
    assert result["retrieval_revision"] == "bm25-v2-suffix-query-v3"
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
    index = Bm25Index({"p1": "ijara"}, corpus_manifest_sha256=MANIFEST)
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
