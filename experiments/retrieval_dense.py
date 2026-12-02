"""Dense rankings over the pinned corpus for the vocabulary experiment."""

import json
import math
import os
import platform
import sys
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from importlib import import_module, metadata
from pathlib import Path
from time import perf_counter
from typing import Any

from huquqim_ml.common.io import json_line, json_lines, sha256_hex, write_new_directory
from huquqim_ml.retrieval.scopes import journey_provision_ids

# Loading a pytorch_model.bin otherwise starts a background request that asks the Hub to
# convert the weights to safetensors. The pinned .bin is what runs; keep the run offline-clean.
os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "true")

DEFAULT_MODEL = "intfloat/multilingual-e5-small"
CHUNK_TOKENS = 384
CHUNK_OVERLAP = 64
DEFAULT_BATCH_SIZE = 32
DEFAULT_DTYPE = "float32"
DTYPES = ("float16", "bfloat16", "float32")
RRF_CONSTANT = 60


@dataclass(frozen=True)
class DenseModel:
    revision: str
    max_sequence_length: int
    query_prefix: str = ""
    passage_prefix: str = ""
    query_prompt_name: str | None = None
    safetensors: bool = True


_RETRIEVAL_TASK = "Given a web search query, retrieve relevant passages that answer the query"
_INSTRUCT_PREFIX = f"Instruct: {_RETRIEVAL_TASK}\nQuery:"

# Pins and formatting were verified from Hub metadata, without downloading weights.
DENSE_MODELS = {
    # https://huggingface.co/intfloat/multilingual-e5-small#usage
    DEFAULT_MODEL: DenseModel(
        "fd1525a9fd15316a2d503bf26ab031a61d056e98", 512, "query: ", "passage: "
    ),
    # https://huggingface.co/intfloat/multilingual-e5-large-instruct#sentence-transformers
    "intfloat/multilingual-e5-large-instruct": DenseModel(
        "274baa43b0e13e37fafa6428dbc7938e62e5c439", 512, _INSTRUCT_PREFIX + " "
    ),
    # https://huggingface.co/BAAI/bge-m3#faq
    # The pinned revision publishes only pytorch_model.bin; safetensors exist only in
    # unmerged community conversion PRs.
    "BAAI/bge-m3": DenseModel("5617a9f61b028005a4858fdac845db406aefb181", 8192, safetensors=False),
    # https://huggingface.co/Snowflake/snowflake-arctic-embed-l-v2.0#using-sentence-transformers
    "Snowflake/snowflake-arctic-embed-l-v2.0": DenseModel(
        "ac6544c8a46e00af67e330e85a9028c66b8cfd9a", 8192, "query: ", query_prompt_name="query"
    ),
    # https://huggingface.co/Qwen/Qwen3-Embedding-0.6B#sentence-transformers-usage
    "Qwen/Qwen3-Embedding-0.6B": DenseModel(
        "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
        32768,
        _INSTRUCT_PREFIX,
        query_prompt_name="query",
    ),
    # https://huggingface.co/Qwen/Qwen3-Embedding-4B#sentence-transformers-usage
    "Qwen/Qwen3-Embedding-4B": DenseModel(
        "5cf2132abc99cad020ac570b19d031efec650f2b",
        32768,
        _INSTRUCT_PREFIX,
        query_prompt_name="query",
    ),
}


def passage_chunks(text: str, offsets: list[tuple[int, int]]) -> list[str]:
    """Slice the original input using overlapping tokenizer offsets."""
    chunks = []
    for start in range(0, len(offsets), CHUNK_TOKENS - CHUNK_OVERLAP):
        end = min(start + CHUNK_TOKENS, len(offsets))
        chunks.append(text[offsets[start][0] : offsets[end - 1][1]])
        if end == len(offsets):
            break
    return chunks


def rank_passages(
    ids: list[str], scores: list[float], depth: int, *, journey: str | None = None
) -> list[str]:
    """Rank unique provisions by their best chunk score within the eligible acts."""
    return _rank_passages(ids, scores, depth, journey_provision_ids(journey, ids))


def _rank_passages(
    ids: list[str], scores: list[float], depth: int, allowed: frozenset[str] | None
) -> list[str]:
    best: dict[str, float] = {}
    for provision, score in zip(ids, scores, strict=True):
        if allowed is not None and provision not in allowed:
            continue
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


def save_passage_vectors(
    output: Path,
    vectors: Any,
    ids: list[str],
    chunk_numbers: list[int],
    description: dict[str, Any],
) -> dict[str, Any]:
    """Write passage vectors as raw little-endian float32 rows with their provision IDs.

    The directory is created once and never replaced. Load the vectors later with
    ``numpy.fromfile(path, dtype="<f4").reshape(shape)``.
    """
    rows, width = (int(size) for size in vectors.shape)
    if rows != len(ids) or rows != len(chunk_numbers):
        raise ValueError("vector rows do not match the chunk list")
    vector_bytes = vectors.astype("<f4", order="C").tobytes()
    if len(vector_bytes) != rows * width * 4:
        raise ValueError("vector bytes do not match the float32 shape")
    chunk_bytes = json_lines(
        {"row": row, "provision_version_id": provision, "chunk": number}
        for row, (provision, number) in enumerate(zip(ids, chunk_numbers, strict=True))
    )
    files = {
        "passages.f32": sha256_hex(vector_bytes),
        "chunks.jsonl": sha256_hex(chunk_bytes),
    }
    summary = {
        "layout": "float32 little-endian, row-major, L2-normalized",
        "shape": [rows, width],
        "files": files,
    }
    metadata = description | summary
    write_new_directory(
        output,
        {
            "passages.f32": vector_bytes,
            "chunks.jsonl": chunk_bytes,
            "metadata.json": json_line(metadata),
        },
    )
    return summary


def dense_rankings(
    corpus: Path,
    questions: list[str],
    device: str,
    depth: int,
    *,
    model_name: str = DEFAULT_MODEL,
    batch_size: int = DEFAULT_BATCH_SIZE,
    dtype: str = DEFAULT_DTYPE,
    vectors_dir: Path | None = None,
) -> tuple[list[list[str]], dict[str, Any]]:
    batch = rank_dense_batch(
        corpus,
        questions,
        device,
        depth,
        model_name=model_name,
        batch_size=batch_size,
        dtype=dtype,
        vectors_dir=vectors_dir,
    )
    return batch.full_corpus, batch.metadata


@dataclass(frozen=True)
class DenseRankingBatch:
    full_corpus: list[list[str]]
    scoped: list[list[str]] | None
    metadata: dict[str, Any]


def rank_dense_batch(
    corpus: Path,
    questions: list[str],
    device: str,
    depth: int,
    *,
    model_name: str = DEFAULT_MODEL,
    batch_size: int = DEFAULT_BATCH_SIZE,
    dtype: str = DEFAULT_DTYPE,
    vectors_dir: Path | None = None,
    journeys: Sequence[str | None] | None = None,
) -> DenseRankingBatch:
    """Use one embedding pass for full-corpus and optional scoped rankings."""
    if journeys is not None and len(journeys) != len(questions):
        raise ValueError("provide one journey per dense query")
    spec = DENSE_MODELS.get(model_name)
    if spec is None:
        raise ValueError(f"unsupported dense model: {model_name}")
    if batch_size < 1:
        raise ValueError("batch size must be positive")
    if dtype not in DTYPES:
        raise ValueError(f"unsupported dense dtype: {dtype}")
    # Fail before the slow model load instead of after encoding.
    if vectors_dir is not None:
        if vectors_dir.exists() or vectors_dir.is_symlink():
            raise FileExistsError(f"vector output already exists: {vectors_dir}")
        if not vectors_dir.parent.is_dir():
            raise FileNotFoundError(f"vector output parent is missing: {vectors_dir.parent}")

    # The experiment runner verifies the corpus manifest before invoking the encoder.
    started = perf_counter()
    print(f"loading {model_name} on {device}", file=sys.stderr, flush=True)
    torch = import_module("torch")
    package = import_module("sentence_transformers")
    model = package.SentenceTransformer(
        model_name,
        revision=spec.revision,
        device=device,
        trust_remote_code=False,
        model_kwargs={"use_safetensors": spec.safetensors, "torch_dtype": getattr(torch, dtype)},
    )
    model.max_seq_length = spec.max_sequence_length
    if spec.query_prompt_name and model.prompts.get(spec.query_prompt_name) != spec.query_prefix:
        raise ValueError(f"unexpected query prompt for {model_name}@{spec.revision}")
    model_loaded = perf_counter()
    options = {
        "batch_size": batch_size,
        "normalize_embeddings": True,
        "convert_to_numpy": True,
        "show_progress_bar": True,
    }
    ids = []
    chunk_numbers = []
    passages = []
    search_bytes = (corpus / "search.jsonl").read_bytes()
    lines = search_bytes.splitlines()
    for line in lines:
        row = json.loads(line)
        text = row["search_text"]
        offsets = model.tokenizer(
            text, add_special_tokens=False, truncation=False, return_offsets_mapping=True
        )["offset_mapping"]
        for number, chunk in enumerate(passage_chunks(text, offsets)):
            passages.append(spec.passage_prefix + chunk)
            ids.append(row["provision_version_id"])
            chunk_numbers.append(number)
    chunked = perf_counter()
    print(f"{len(lines)} articles -> {len(passages)} chunks", file=sys.stderr, flush=True)
    if not passages:
        raise ValueError("the dense corpus contains no passages to encode")
    allowed = (
        {journey: journey_provision_ids(journey, ids) for journey in dict.fromkeys(journeys)}
        if journeys is not None
        else {}
    )
    print("encoding passages", file=sys.stderr, flush=True)
    document_vectors = model.encode(passages, prompt="", **options)
    passages_encoded = perf_counter()
    formatting = {
        "query_prefix": spec.query_prefix,
        "passage_prefix": spec.passage_prefix,
        "query_prompt_name": spec.query_prompt_name,
    }
    vectors = None
    if vectors_dir is not None:
        print(f"saving passage vectors to {vectors_dir}", file=sys.stderr, flush=True)
        description = {
            "model": model_name,
            "revision": spec.revision,
            "formatting": formatting,
            "max_sequence_length": spec.max_sequence_length,
            "model_dtype": dtype,
            "chunk_tokens": CHUNK_TOKENS,
            "chunk_overlap": CHUNK_OVERLAP,
            "corpus_manifest_sha256": sha256_hex((corpus / "manifest.json").read_bytes()),
            "search_sha256": sha256_hex(search_bytes),
        }
        vectors = save_passage_vectors(
            vectors_dir, document_vectors, ids, chunk_numbers, description
        )
    vectors_saved = perf_counter()
    print("encoding queries", file=sys.stderr, flush=True)
    if spec.query_prompt_name:
        query_vectors = model.encode(questions, prompt_name=spec.query_prompt_name, **options)
    else:
        queries = [spec.query_prefix + question for question in questions]
        query_vectors = model.encode(queries, prompt="", **options)
    queries_encoded = perf_counter()
    scores: list[list[float]] = (query_vectors @ document_vectors.T).tolist() if questions else []
    rankings = [rank_passages(ids, row_scores, depth) for row_scores in scores]
    scoped = (
        [
            full if allowed[journey] is None else _rank_passages(ids, row, depth, allowed[journey])
            for journey, row, full in zip(journeys, scores, rankings, strict=True)
        ]
        if journeys is not None
        else None
    )
    finished = perf_counter()
    print(f"done in {finished - started:.3f} s", file=sys.stderr, flush=True)
    report = {
        "model": model_name,
        "revision": spec.revision,
        "weights": "safetensors" if spec.safetensors else "pytorch_model.bin",
        "formatting": formatting,
        "max_sequence_length": spec.max_sequence_length,
        "dtype": dtype,
        "device": device,
        "gpu_name": torch.cuda.get_device_name(device) if device.startswith("cuda") else None,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "machine": platform.machine(),
        "python": platform.python_version(),
        "packages": {
            name: metadata.version(name)
            for name in ("sentence-transformers", "transformers", "numpy", "torch")
        },
        "chunk_tokens": CHUNK_TOKENS,
        "chunk_overlap": CHUNK_OVERLAP,
        "articles": len(lines),
        "chunks": len(passages),
        "batch_size": batch_size,
        "rrf_constant": RRF_CONSTANT,
        "index_seconds": round(passages_encoded - model_loaded, 3),
        "query_batch_seconds": round(finished - vectors_saved, 3),
        "vectors": vectors,
        "timings": {
            "load_seconds": round(model_loaded - started, 3),
            "chunk_seconds": round(chunked - model_loaded, 3),
            "passage_encode_seconds": round(passages_encoded - chunked, 3),
            "save_seconds": round(vectors_saved - passages_encoded, 3),
            "query_encode_seconds": round(queries_encoded - vectors_saved, 3),
            "rank_seconds": round(finished - queries_encoded, 3),
            "total_seconds": round(finished - started, 3),
        },
    }
    return DenseRankingBatch(rankings, scoped, report)
