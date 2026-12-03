"""Validate the portable evidence record used by release CI."""

import json
import sys
from pathlib import Path
from typing import Any

from jsonschema import Draft7Validator

from huquqim_ml.common.io import json_line, sha256_hex
from huquqim_ml.contracts import load_schema
from huquqim_ml.generate.prompt import INTERVIEW_PROMPT_VERSION, PLAN_PROMPT_VERSION, PROMPT_VERSION
from huquqim_ml.generate.verify import VERIFIER_VERSION


def validate_release(record: dict[str, Any], version: str) -> None:
    error = next(Draft7Validator(load_schema("setup_release")).iter_errors(record), None)
    if error:
        raise ValueError(f"invalid release record at {error.json_path}: {error.message}")
    setup = record["setup"]
    if record["version"] != version:
        raise ValueError("release version differs from tag")
    if sha256_hex(json_line(setup)) != record["setup_sha256"]:
        raise ValueError("setup digest mismatch")
    if (
        record["source_run_id"] != setup["source_run_id"]
        or record["run_identity"] != setup["run_identity"]
        or record["commit"] != setup["code"].get("commit")
        or setup["code"].get("dirty") is not False
        or record["data"] != setup["data"]
        or record["dvc_versions"] != setup.get("dvc_versions")
    ):
        raise ValueError("setup identity differs from release record")
    if setup["prompt_version"] not in {
        PROMPT_VERSION,
        INTERVIEW_PROMPT_VERSION,
        PLAN_PROMPT_VERSION,
    }:
        raise ValueError("prompt version differs from code")
    if setup["verifier_version"] != VERIFIER_VERSION:
        raise ValueError("verifier version differs from code")
    gates = record["validation"]["gates"]
    if any(not isinstance(gate, dict) or gate.get("passed") is not True for gate in gates.values()):
        raise ValueError("all release gates must pass")


def main() -> None:
    tag = sys.argv[1]
    if not tag.startswith("setup-v"):
        raise ValueError("expected a setup-v tag")
    version = tag.removeprefix("setup-v")
    path = Path("releases") / f"setup-{version}.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    validate_release(record, version)
    print(f"validated {path}")


if __name__ == "__main__":
    main()
