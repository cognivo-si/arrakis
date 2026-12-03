"""Exercise the setup registry with isolated SQLite metadata and local artifacts."""

import asyncio
import json
import logging
from pathlib import Path
from typing import Any

import httpx
import pytest

from huquqim_ml import cli, serve
from huquqim_ml.retrieval.release import ReleaseIndex
from huquqim_ml.tracking.registry import MODEL_NAME, SetupRegistry

SHA = "a" * 64


@pytest.fixture
def registry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SetupRegistry:
    monkeypatch.chdir(tmp_path)
    pytest.importorskip("mlflow")
    registry = SetupRegistry(f"sqlite:///{tmp_path}/registry.db")
    registry.client.create_experiment("setups", artifact_location=(tmp_path / "artifacts").as_uri())
    return registry


def candidate(registry: SetupRegistry, **overrides: str) -> str:
    client = registry.client
    experiment = client.get_experiment_by_name("setups")
    tags = {
        "run.type": "dialogues",
        "run.identity": SHA,
        "split": "test",
        "run.hypothesis": "Evaluate the answer pipeline.",
        "promotion.eligible": "true",
        "validation.status": "passed",
        "evaluation.protocol": "shared-v1",
        "data.dialogues_sha256": SHA,
        "baseline.verdict": "better",
    } | overrides
    run_id = client.create_run(experiment.experiment_id, tags=tags).info.run_id
    client.log_dict(
        run_id,
        {
            "run_identity": SHA,
            "split": "test",
            "code": {"commit": "b" * 40, "dirty": False},
            "dvc_versions": {"corpus": "c" * 32},
            "data": {"corpus_manifest_sha256": SHA, "dialogues_sha256": SHA},
            "llm": {"weights_sha256": SHA, "format": "gguf", "quantization": "Q4"},
        },
        "lineage/manifest.json",
    )
    client.log_dict(
        run_id,
        {
            "lineage": {
                "corpus_manifest_sha256": SHA,
                "release_id": "release-1",
                "model": "test-llm",
                "prompt_version": "generate-v4.2",
                "verifier_version": "verifier-v2",
                "retrieval": {"method": "bm25", "retrieval_revision": "bm25-r1", "top_k": 8},
            }
        },
        "evaluation/report.json",
    )
    client.log_dict(
        run_id,
        {"status": "passed", "promotion_eligible": True, "gates": {"risk": {"passed": True}}},
        "evaluation/validation_report.json",
    )
    client.log_metric(run_id, "risk_recall", 1.0)
    client.set_terminated(run_id)
    return str(run_id)


def test_registry_refuses_ineligible_runs(registry: SetupRegistry) -> None:
    for key, value, message in (
        ("split", "dev", "requires_test_split"),
        ("promotion.eligible", "false", "ineligible"),
        ("validation.status", "rejected", "validation_rejected"),
    ):
        with pytest.raises(ValueError, match=message):
            registry.register(candidate(registry, **{key: value}))
    assert not registry.client.search_registered_models()


def test_registry_cli_promotion_comparison_and_rollback(
    registry: SetupRegistry, capsys: pytest.CaptureFixture[str]
) -> None:
    def command(*args: str) -> dict[str, Any]:
        cli.main([*args, "--mlflow-tracking-uri", registry.uri])
        data: dict[str, Any] = json.loads(capsys.readouterr().out)
        return data

    first = candidate(registry)
    v1 = command("register-setup", "--run-id", first)["version"]
    assert command("register-setup", "--run-id", first)["version"] == v1
    command("promote", "--version", v1, "--approved-by", "operator")
    with pytest.raises(ValueError, match="no previous champion"):
        registry.rollback("operator", "test rollback")
    second = candidate(registry)
    v2 = command("register-setup", "--run-id", second)["version"]
    assert command("register-setup", "--run-id", first)["version"] == v1
    result = command(
        "compare-to-baseline",
        "--candidate",
        second,
        "--baseline",
        "champion",
        "--metrics",
        "risk_recall",
    )
    assert result["baseline_run_id"] == first
    assert result["verdict"] == "inconclusive"
    with pytest.raises(ValueError, match="baseline.verdict=inconclusive"):
        registry.promote(v2, "operator", False)
    registry.client.set_tag(second, "baseline.verdict", "worse")
    with pytest.raises(ValueError, match="baseline.verdict=worse"):
        registry.promote(v2, "operator", True)
    registry.client.set_tag(second, "baseline.verdict", "inconclusive")
    command("promote", "--version", v2, "--approved-by", "reviewer", "--accept-inconclusive")
    champion = command("show-champion")
    assert champion["version"] == v2 and champion["source_run_id"] == second
    assert champion["setup"]["release_id"] == "release-1"
    version = registry.client.get_model_version(MODEL_NAME, v2)
    assert version.tags["setup.sha256"] == champion["setup_sha256"]
    assert version.tags["previous_champion"] == v1
    assert version.tags["approved_by"] == "reviewer"
    assert version.tags["data.corpus_manifest_sha256"] == SHA
    assert version.tags["run.hypothesis"] == "Evaluate the answer pipeline."
    command("rollback", "--approved-by", "operator", "--reason", "latency regression")
    assert command("show-champion")["version"] == v1
    assert (
        registry.client.get_model_version(MODEL_NAME, v2).tags["rollback.reason"]
        == "latency regression"
    )


@pytest.mark.parametrize("digest, expected", [(SHA, "3"), ("", "unregistered")])
def test_setup_identity_in_readiness_headers_and_request_events(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, digest: str, expected: str
) -> None:
    monkeypatch.setenv("HUQUQIM_SETUP_VERSION", "3")
    monkeypatch.setenv("HUQUQIM_SETUP_SHA256", digest)
    caplog.set_level(logging.INFO, logger="uvicorn.error")
    app = serve.create_app(ReleaseIndex("release", "bm25", None), "token")

    async def probe() -> None:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            ready = (await client.get("/readyz", headers={"Authorization": "Bearer token"})).json()
            assert ready["setup_version"] == expected
            assert ready["setup_sha256"] == (digest or "unregistered")
            for operation in ("analyze", "generate"):
                response = await client.post(f"/internal/v1/{operation}", json={})
                assert (
                    response.status_code == 401 and response.headers["X-Setup-Version"] == expected
                )

    asyncio.run(probe())
    events = [json.loads(r.getMessage()) for r in caplog.records if r.name.endswith("huquqim_ml")]
    assert len(events) == 2
    assert all(
        e["setup_version"] == expected and e["setup_sha256"] == (digest or "unregistered")
        for e in events
    )
