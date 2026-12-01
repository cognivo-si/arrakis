import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from huquqim_ml import serve
from huquqim_ml.common.io import sha256_hex
from huquqim_ml.retrieval.release import build_indexes
from tests.analyze.test_http import FIXTURES, RELEASE, TOKEN, exchange


def test_factory_restores_previous_pinned_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    previous, candidate = tmp_path / "previous", tmp_path / "candidate"
    build_indexes(FIXTURES / "release", previous, "exact")
    build_indexes(FIXTURES / "release", candidate, "prefix5")
    previous_sha = sha256_hex((previous / "manifest.json").read_bytes())
    candidate_sha = sha256_hex((candidate / "manifest.json").read_bytes())
    monkeypatch.setenv("HUQUQIM_RELEASE_ID", RELEASE)
    monkeypatch.setenv("HUQUQIM_SERVICE_TOKEN", TOKEN)
    monkeypatch.delenv("HUQUQIM_MODEL_BASE_URL", raising=False)

    async def probe(directory: Path, digest: str) -> tuple[Any, Any]:
        monkeypatch.setenv("HUQUQIM_INDEX_DIR", str(directory))
        monkeypatch.setenv("HUQUQIM_INDEX_MANIFEST_SHA256", digest)
        app = serve.create_app_from_env()
        ready_status, ready = await exchange(app, path="/readyz")
        assert ready_status == 200
        request = {
            "request_id": "rollback-probe",
            "release_id": RELEASE,
            "question": "Fixture housing act §7",
            "locale": "uz_latn",
            "facts": [],
        }
        status, result = await exchange(app, json.dumps(request).encode())
        assert status == 200
        assert result["candidates"][0]["provision_version_id"] == "fixture-P3-v1"
        return ready, result

    baseline = asyncio.run(probe(previous, previous_sha))
    with pytest.raises(ValueError, match="index manifest checksum mismatch"):
        asyncio.run(probe(candidate, previous_sha))
    updated = asyncio.run(probe(candidate, candidate_sha))
    assert updated[1]["retrieval_revision"] != baseline[1]["retrieval_revision"]
    assert asyncio.run(probe(previous, previous_sha)) == baseline
