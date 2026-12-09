"""Release gate rejects mismatched or incomplete promotion evidence."""

import copy
from typing import Any

import pytest

from huquqim_ml.common.io import json_line, sha256_hex
from huquqim_ml.tracking.release import validate_release


def record() -> dict[str, Any]:
    data = {"corpus_manifest_sha256": "a" * 64}
    setup = {
        "source_run_id": "run",
        "run_identity": "b" * 64,
        "prompt_version": "generate-v4.2",
        "verifier_version": "verifier-v2",
        "code": {"commit": "c" * 40, "dirty": False},
        "data": data,
        "dvc_versions": {"corpus": "d" * 32},
    }
    return {
        "schema_version": 1,
        "version": "2",
        "setup": setup,
        "setup_sha256": sha256_hex(json_line(setup)),
        "source_run_id": "run",
        "run_identity": "b" * 64,
        "commit": "c" * 40,
        "data": data.copy(),
        "dvc_versions": {"corpus": "d" * 32},
        "validation": {
            "status": "passed",
            "promotion_eligible": True,
            "gates": {"risk": {"passed": True}},
        },
        "split": "test",
        "baseline_verdict": "better",
        "approved_by": "reviewer",
    }


def test_valid_release() -> None:
    validate_release(record(), "2")


@pytest.mark.parametrize(
    "case", ["version", "split", "verdict", "gate", "prompt", "verifier", "digest", "dvc", "run"]
)
def test_release_rejects_invalid_evidence(case: str) -> None:
    r = copy.deepcopy(record())
    if case == "version":
        r["version"] = "3"
    elif case == "split":
        r["split"] = "dev"
    elif case == "verdict":
        r["baseline_verdict"] = "worse"
    elif case == "gate":
        r["validation"]["gates"]["risk"]["passed"] = False
    elif case in ("prompt", "verifier"):
        r["setup"][case + "_version"] = "stale"
        r["setup_sha256"] = sha256_hex(json_line(r["setup"]))
    elif case == "digest":
        r["setup_sha256"] = "d" * 64
    elif case == "dvc":
        r["dvc_versions"] = {}
    else:
        r["source_run_id"] = "other"
    with pytest.raises(ValueError):
        validate_release(r, "2")
