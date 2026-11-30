import json
from pathlib import Path

import pytest
from jsonschema import Draft7Validator

from huquqim_ml.analyze import analyze
from huquqim_ml.contracts import definition
from huquqim_ml.retrieval import Bm25Index

EXAMPLES = json.loads(
    (Path(__file__).parents[1] / "fixtures" / "analyze_examples.json").read_text()
)
REQUEST = Draft7Validator(definition("analyze", "AnalyzeRequest"))
RESPONSE = Draft7Validator(definition("analyze", "AnalyzeResponse"))


@pytest.mark.parametrize("name", ["ml_example", "ml_example_empty"])
def test_shared_exchange(name: str) -> None:
    request = EXAMPLES["ml_example"]["request"]
    response = EXAMPLES[name]["response"]
    REQUEST.validate(request)
    RESPONSE.validate(response)
    assert response["request_id"] == request["request_id"]
    assert response["release_id"] == request["release_id"]
    expected_ids = ["fixture-P1-v1"] if name == "ml_example" else []
    assert [item["provision_version_id"] for item in response["candidates"]] == expected_ids


def test_response_accepts_a_ranked_list_of_candidates() -> None:
    response = {
        **EXAMPLES["ml_example"]["response"],
        "candidates": [
            {"provision_version_id": "fixture-P2-v1", "score": 1.5},
            {"provision_version_id": "fixture-P1-v1", "score": 1},
        ],
    }
    RESPONSE.validate(response)


def test_mention_offsets_select_text_in_the_original_question() -> None:
    example = EXAMPLES["mention_example"]
    question, mention = example["question"], example["mention"]
    REQUEST.validate({**EXAMPLES["ml_example"]["request"], "question": question})
    RESPONSE.validate({**EXAMPLES["ml_example"]["response"], "mentions": [mention]})
    assert 0 <= mention["start"] < mention["end"] <= len(question)
    assert question[mention["start"] : mention["end"]] == example["expected_substring"]


def test_analyze_extracts_the_shared_mention_example() -> None:
    example = EXAMPLES["mention_example"]
    manifest = "a" * 64
    index = Bm25Index({"p1": "hayot"}, corpus_manifest_sha256=manifest)
    request = {
        **EXAMPLES["ml_example"]["request"],
        "release_id": f"dev-{manifest}",
        "question": example["question"],
        "history": [{"role": "user", "text": "Xarid sanasi: 2026-07-10."}],
        "facts": [],
    }
    response = analyze(index, request)
    RESPONSE.validate(response)
    assert response["mentions"] == [example["mention"]]
    for supplied in ("full", None):
        request["facts"] = [{"field": "payment_status", "value": supplied}]
        assert analyze(index, request)["mentions"] == []


@pytest.mark.parametrize("top_k", [0, 21])
def test_request_rejects_out_of_range_top_k(top_k: int) -> None:
    assert not REQUEST.is_valid({**EXAMPLES["ml_example"]["request"], "top_k": top_k})


def test_candidate_requires_a_score() -> None:
    response = EXAMPLES["ml_example"]["response"]
    assert not RESPONSE.is_valid({**response, "candidates": [{"provision_version_id": "p1"}]})
