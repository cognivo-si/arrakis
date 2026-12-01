"""Multilingual E5 rankings for the offline vocabulary experiment."""

import json
import math
import platform
from collections import defaultdict
from importlib import import_module, metadata
from pathlib import Path
from time import perf_counter
from typing import Any

MODEL = "intfloat/multilingual-e5-small"
REVISION = "fd1525a9fd15316a2d503bf26ab031a61d056e98"
CHUNK_TOKENS = 384
CHUNK_OVERLAP = 64
BATCH_SIZE = 32
RRF_CONSTANT = 60


def passage_chunks(text: str, offsets: list[tuple[int, int]]) -> list[str]:
    """Slice the original input using overlapping tokenizer offsets."""
    chunks = []
    for start in range(0, len(offsets), CHUNK_TOKENS - CHUNK_OVERLAP):
        end = min(start + CHUNK_TOKENS, len(offsets))
        chunks.append(text[offsets[start][0] : offsets[end - 1][1]])
        if end == len(offsets):
            break
    return chunks


def rank_passages(ids: list[str], scores: list[float], depth: int) -> list[str]:
    best: dict[str, float] = {}
    for provision, score in zip(ids, scores, strict=True):
        if not math.isfinite(score):
            raise ValueError("embedding similarity must be finite")
        best[provision] = max(score, best.get(provision, -math.inf))
    return sorted(best, key=lambda provision: (-best[provision], provision))[:depth]


def reciprocal_rank_fusion(lexical: list[str], dense: list[str]) -> list[str]:
    scores: dict[str, float] = defaultdict(float)
    for ranking in (lexical, dense):
        for rank, provision in enumerate(dict.fromkeys(ranking), start=1):
            scores[provision] += 1 / (RRF_CONSTANT + rank)
    return sorted(scores, key=lambda provision: (-scores[provision], provision))


def e5_rankings(
    corpus: Path, questions: list[str], device: str, depth: int
) -> tuple[list[list[str]], dict[str, Any]]:
    # The experiment runner verifies the corpus manifest before invoking the encoder.
    package = import_module("sentence_transformers")
    model = package.SentenceTransformer(
        MODEL,
        revision=REVISION,
        device=device,
        trust_remote_code=False,
        model_kwargs={"use_safetensors": True},
    )
    options = {"batch_size": BATCH_SIZE, "normalize_embeddings": True, "convert_to_numpy": True}
    index_started = perf_counter()
    ids = []
    passages = []
    for line in (corpus / "search.jsonl").read_bytes().splitlines():
        row = json.loads(line)
        text = row["search_text"]
        offsets = model.tokenizer(
            text, add_special_tokens=False, truncation=False, return_offsets_mapping=True
        )["offset_mapping"]
        for chunk in passage_chunks(text, offsets):
            passages.append(f"passage: {chunk}")
            ids.append(row["provision_version_id"])
    document_vectors = model.encode(passages, **options)
    index_seconds = perf_counter() - index_started
    query_started = perf_counter()
    query_vectors = model.encode([f"query: {question}" for question in questions], **options)
    scores: list[list[float]] = (query_vectors @ document_vectors.T).tolist()
    rankings = [rank_passages(ids, row_scores, depth) for row_scores in scores]
    return rankings, {
        "model": MODEL,
        "revision": REVISION,
        "device": device,
        "machine": platform.machine(),
        "python": platform.python_version(),
        "packages": {
            name: metadata.version(name)
            for name in ("sentence-transformers", "transformers", "numpy", "torch")
        },
        "chunk_tokens": CHUNK_TOKENS,
        "chunk_overlap": CHUNK_OVERLAP,
        "chunks": len(passages),
        "batch_size": BATCH_SIZE,
        "rrf_constant": RRF_CONSTANT,
        "index_seconds": round(index_seconds, 3),
        "query_batch_seconds": round(perf_counter() - query_started, 3),
    }
