"""Freeze evaluation inputs and keep declared question families in one split."""

import json
import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from huquqim_ml.common.io import json_line, sha256_hex, write_new_directory
from huquqim_ml.evaluation.cases import EvalCase, evidence_groups, load_cases
from huquqim_ml.generate import read_provisions

SCHEMA_VERSION = "1"


def split_counts(cases: Sequence[EvalCase]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    families: dict[str, str] = {}
    for case in cases:
        label = case.get("benchmark")
        if label is None:
            raise ValueError(f"case {case['id']} requires benchmark metadata")
        family, split = label["family_id"], label["split"]
        if families.setdefault(family, split) != split:
            raise ValueError(f"case family {family!r} appears in both dev and test")
        expected = case.get("analysis", {}).get("expected", {}).get("journey")
        if expected is not None and expected != label["journey"]:
            raise ValueError(f"case {case['id']} has conflicting journey labels")
        counts[split] += 1
    if not counts["dev"] or not counts["test"]:
        raise ValueError("a frozen benchmark requires nonempty dev and test splits")
    return dict(counts)


def freeze_benchmark(corpus: Path, case_file: Path, output: Path) -> dict[str, Any]:
    cases, digest = load_cases(case_file)
    counts = split_counts(cases)
    corpus_digest = sha256_hex((corpus / "manifest.json").read_bytes())
    provisions = read_provisions(corpus)
    unknown = sorted(
        {pid for case in cases for group in evidence_groups(case) for pid in group}
        - provisions.keys()
    )
    if unknown:
        raise ValueError(f"labels name provisions that are not in the corpus: {unknown}")
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "cases_sha256": digest,
        "corpus_manifest_sha256": corpus_digest,
        "split_counts": counts,
    }
    write_new_directory(output, {"manifest.json": json_line(manifest)})
    return manifest


def verify_benchmark(
    directory: Path, cases: Sequence[EvalCase], cases_sha256: str
) -> tuple[str, str]:
    """Check all rows before split selection and return the pinned corpus and benchmark digests."""
    content = (directory / "manifest.json").read_bytes()
    manifest = json.loads(content)
    if not isinstance(manifest, dict) or manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported benchmark manifest")
    if manifest.get("cases_sha256") != cases_sha256:
        raise ValueError("case file digest differs from the frozen benchmark")
    if manifest.get("split_counts") != split_counts(cases):
        raise ValueError("case split counts differ from the frozen benchmark")
    corpus_digest = manifest.get("corpus_manifest_sha256")
    if not isinstance(corpus_digest, str) or not re.fullmatch(r"[0-9a-f]{64}", corpus_digest):
        raise ValueError("invalid corpus digest in benchmark manifest")
    return corpus_digest, sha256_hex(content)
