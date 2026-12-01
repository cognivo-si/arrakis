"""Compare DigitalUz query vocabulary with a verified LexUZ development corpus."""

import argparse
import json
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from hashlib import file_digest
from pathlib import Path
from typing import Any

from huquqim_ml.common.io import json_lines, sha256_hex
from huquqim_ml.corpus import verify_corpus
from huquqim_ml.retrieval.bm25 import tokenize
from huquqim_ml.retrieval.transliteration import use_uzbek_transliteration

DATASET = "Digitaluz/uzbek-language-corpus"
REVISION = "69767c13e8b22eba7ac23ce1e99bb72a6e048cf0"
FIELDS = ("id", "source", "register", "script", "word_count", "text")
SCRIPTS = ("Latin", "Cyrillic")
MAX_WORDS = 250
PROBES = Path(__file__).with_name("digitaluz_terms.json")
_CYRILLIC = re.compile(r"[\u0400-\u052f]")


def sample_posts(rows: Iterable[Mapping[str, Any]], per_script: int) -> list[Mapping[str, Any]]:
    """Pick up to the same limit per script from short conversational Telegram posts."""
    if per_script < 1:
        raise ValueError("sample size must be positive")
    by_script: dict[str, dict[str, Mapping[str, Any]]] = {script: {} for script in SCRIPTS}
    for row in rows:
        if (
            row["source"] == "Telegram"
            and row["register"] == "Conversational"
            and row["script"] in by_script
            and 0 < row["word_count"] <= MAX_WORDS
        ):
            by_script[row["script"]].setdefault(row["id"], row)
    return [group[doc_id] for group in by_script.values() for doc_id in sorted(group)[:per_script]]


def _phrase(text: str, *, transliterate: bool = False) -> str:
    return " " + " ".join(tokenize(text, transliterate=transliterate)) + " "


def profile_terms(
    sample: Iterable[Mapping[str, Any]], legal_texts: Iterable[str], probes: Mapping[str, str]
) -> dict[str, Any]:
    """Count whole-phrase document occurrences and report script normalization signals."""
    candidate_needles = {phrase: _phrase(phrase) for phrase in probes}
    legal_needles = {term: _phrase(term) for term in set(probes.values())}
    legal_counts: Counter[str] = Counter()
    for text in legal_texts:
        normalized = _phrase(text)
        legal_counts.update(term for term, needle in legal_needles.items() if needle in normalized)

    sample_counts: Counter[str] = Counter()
    observed: Counter[tuple[str, str]] = Counter()
    source_ids = []
    residual = without_markers = 0
    for row in sample:
        script, text = row["script"], row["text"]
        cyrillic = script == "Cyrillic"
        normalized = _phrase(text, transliterate=cyrillic)
        sample_counts[script] += 1
        observed.update(
            (phrase, script) for phrase, needle in candidate_needles.items() if needle in normalized
        )
        source_ids.append(row["id"])
        residual += cyrillic and bool(_CYRILLIC.search(normalized))
        without_markers += cyrillic and not use_uzbek_transliteration(text)

    return {
        "reviewed_by": None,
        "sample_documents": {script: sample_counts[script] for script in SCRIPTS},
        "sample_ids_sha256": sha256_hex(json_lines(sorted(source_ids))),
        "cyrillic_documents_with_residual_cyrillic": residual,
        "cyrillic_documents_without_uzbek_markers": without_markers,
        "terms": [
            {
                "phrase": phrase,
                "lexuz_term": term,
                "digitaluz_documents": {script: observed[phrase, script] for script in SCRIPTS},
                "lexuz_documents_with_term": legal_counts[term],
            }
            for phrase, term in probes.items()
        ],
    }


def audit(corpus: Path, rows: Iterable[Mapping[str, Any]], per_script: int) -> dict[str, Any]:
    if verify_corpus(corpus)["slice"] != "core":
        raise ValueError("the vocabulary audit requires the LexUZ core corpus")
    sample = sample_posts(rows, per_script)
    if {row["script"] for row in sample} != set(SCRIPTS):
        raise ValueError("DigitalUz input must contain qualifying posts in both scripts")
    probes = PROBES.read_bytes()
    with (corpus / "search.jsonl").open(encoding="utf-8") as search:
        result = profile_terms(
            sample, (json.loads(line)["search_text"] for line in search), json.loads(probes)
        )
    result["core_manifest_sha256"] = sha256_hex((corpus / "manifest.json").read_bytes())
    result["probe_terms_sha256"] = sha256_hex(probes)
    result["sample_limit_per_script"] = per_script
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("core", type=Path)
    parser.add_argument("parquet", type=Path)
    parser.add_argument("--row-group", type=int, default=0)
    parser.add_argument("--per-script", type=int, default=2000)
    args = parser.parse_args()

    import pyarrow.parquet as pq

    rows = pq.ParquetFile(args.parquet).read_row_group(args.row_group, columns=list(FIELDS))
    report = audit(args.core, rows.to_pylist(), args.per_script)
    with args.parquet.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    report["digitaluz_input"] = {
        "file": args.parquet.name,
        "file_sha256": digest,
        "row_group": args.row_group,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
