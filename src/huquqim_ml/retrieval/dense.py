"""Pinned BGE-M3 embeddings and portable dense retrieval artifacts."""

import json
import math
import os
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from hashlib import file_digest
from importlib import import_module
from itertools import chain
from pathlib import Path
from threading import Lock
from typing import Any, Protocol

from huquqim_ml.common.io import json_line, json_lines, sha256_hex, write_new_directory
from huquqim_ml.common.text import search_copy
from huquqim_ml.corpus.release import RELEASE_INDEX_SHAPE, read_index_provisions, release_index_text
from huquqim_ml.retrieval.bm25 import Bm25Index, Hit
from huquqim_ml.retrieval.scopes import journey_provision_ids

CHUNK_TOKENS = 384
CHUNK_OVERLAP = 64
RRF_CONSTANT = 60
RRF_DEPTH = 20
RETRIEVERS = ("bm25", "dense", "hybrid")
BGE_MODEL = "BAAI/bge-m3"
# https://huggingface.co/BAAI/bge-m3/blob/5617a9f61b028005a4858fdac845db406aefb181/pytorch_model.bin
BGE_WEIGHTS_SHA256 = "b5e0ce3470abf5ef3831aa1bd5553b486803e83251590ab7ff35a117cf6aad38"
BGE_WIDTH = 1024
VECTOR_LAYOUT = "float32 little-endian, row-major, L2-normalized"


@dataclass(frozen=True)
class DenseModel:
    revision: str
    max_sequence_length: int
    query_prefix: str = ""
    passage_prefix: str = ""
    query_prompt_name: str | None = None
    safetensors: bool = True


BGE_SPEC = DenseModel("5617a9f61b028005a4858fdac845db406aefb181", 8192, safetensors=False)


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
    allowed = journey_provision_ids(journey, ids)
    return [pid for pid, _ in top_chunk_scores(ids, scores, depth, allowed)]


def top_chunk_scores(
    ids: Sequence[str], scores: Sequence[float], depth: int, allowed: frozenset[str] | None
) -> list[tuple[str, float]]:
    best: dict[str, float] = {}
    for provision, score in zip(ids, scores, strict=True):
        if allowed is not None and provision not in allowed:
            continue
        if not math.isfinite(score):
            raise ValueError("embedding similarity must be finite")
        best[provision] = max(score, best.get(provision, -math.inf))
    return sorted(best.items(), key=lambda item: (-item[1], item[0]))[:depth]


def reciprocal_rank_fusion(lexical: list[str], dense: list[str]) -> list[str]:
    return [pid for pid, _ in fused_scores(lexical, dense)]


def fused_scores(lexical: Iterable[str], dense: Iterable[str]) -> list[tuple[str, float]]:
    scores: dict[str, float] = defaultdict(float)
    for ranking in (lexical, dense):
        for rank, provision in enumerate(dict.fromkeys(ranking), start=1):
            scores[provision] += 1 / (RRF_CONSTANT + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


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
    if rows != len(ids):
        raise ValueError("vector rows do not match the chunk list")
    vector_bytes = vectors.astype("<f4", order="C").tobytes()
    files, summary = vector_files(vector_bytes, width, ids, chunk_numbers)
    write_new_directory(
        output,
        files | {"metadata.json": json_line(description | summary)},
    )
    return summary


def vector_files(
    vector_bytes: bytes, width: int, ids: Sequence[str], chunk_numbers: Sequence[int]
) -> tuple[dict[str, bytes], dict[str, Any]]:
    """Serialize row-major little-endian float32 vectors and their chunk identities."""
    if width < 1 or len(vector_bytes) != len(ids) * width * 4:
        raise ValueError("vector bytes do not match the float32 shape")
    files = {
        "passages.f32": vector_bytes,
        "chunks.jsonl": json_lines(
            {"row": row, "provision_version_id": provision, "chunk": number}
            for row, (provision, number) in enumerate(zip(ids, chunk_numbers, strict=True))
        ),
    }
    return files, {
        "layout": VECTOR_LAYOUT,
        "shape": [len(ids), width],
        "files": {name: sha256_hex(content) for name, content in files.items()},
    }


def bge_configuration(weights_sha256: str | None = None) -> dict[str, Any]:
    """Vector metadata identity; ``weights_sha256`` differs only for a fine-tuned checkpoint."""
    return {
        "model": BGE_MODEL,
        "revision": BGE_SPEC.revision,
        "weight_sha256": weights_sha256 or BGE_WEIGHTS_SHA256,
        "chunk_tokens": CHUNK_TOKENS,
        "chunk_overlap": CHUNK_OVERLAP,
        "dtype": "float32",
    }


@dataclass(frozen=True)
class PassageVectors:
    data: bytes
    ids: tuple[str, ...]


class Encoder(Protocol):
    def offsets(self, text: str) -> list[tuple[int, int]]: ...

    def passage_bytes(self, texts: list[str]) -> bytes: ...

    def score(self, question: str, passages: PassageVectors) -> list[float]: ...


class BgeEncoder:
    """Load the verified local BGE-M3 snapshot and embed text offline.

    Initialization sets `HF_HUB_OFFLINE=1` and
    `DISABLE_SAFETENSORS_CONVERSION=true` for the entire process before
    importing the model stack. The flags stay set for the serving process.
    """

    def __init__(
        self, directory: Path, device: str = "cpu", *, weights_sha256: str | None = None
    ) -> None:
        """Load the pinned base snapshot, or an evaluation checkpoint named by its digest.

        A fine-tuned checkpoint (offline evaluation only, never serving) is accepted when
        the caller passes the SHA-256 of its ``model.safetensors`` or ``pytorch_model.bin``.
        """
        # Check the exact pinned weights before importing or calling the model stack.
        directory = directory.resolve(strict=True)
        if not directory.is_dir():
            raise ValueError("BGE-M3 requires a local model directory")
        expected = weights_sha256 or BGE_WEIGHTS_SHA256
        weights_file = directory / "pytorch_model.bin"
        if expected != BGE_WEIGHTS_SHA256 and not weights_file.exists():
            weights_file = directory / "model.safetensors"
        with weights_file.open("rb") as weights:
            digest = file_digest(weights, "sha256").hexdigest()
        if digest != expected:
            raise ValueError(f"BGE-M3 {weights_file.name} SHA-256 mismatch")
        self.weights_sha256 = expected
        use_safetensors = weights_file.name == "model.safetensors"
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["DISABLE_SAFETENSORS_CONVERSION"] = "true"
        try:
            package = import_module("sentence_transformers")
            self._numpy = import_module("numpy")
        except ModuleNotFoundError as error:
            raise ValueError("dense retrieval requires the dense extra") from error
        # Use the pinned Transformer/CLS/Normalize stack directly.
        # https://huggingface.co/BAAI/bge-m3/blob/5617a9f61b028005a4858fdac845db406aefb181/modules.json
        # https://sbert.net/docs/sentence_transformer/usage/custom_models.html
        offline = {"local_files_only": True, "trust_remote_code": False}
        transformer = package.models.Transformer(
            str(directory),
            max_seq_length=BGE_SPEC.max_sequence_length,
            model_args=offline | {"use_safetensors": use_safetensors, "weights_only": True},
            tokenizer_args=offline.copy(),
            config_args=offline.copy(),
        )
        self._tokenizer = transformer.tokenizer
        self._model = package.SentenceTransformer(
            modules=[
                transformer,
                package.models.Pooling(BGE_WIDTH, pooling_mode="cls"),
                package.models.Normalize(),
            ],
            device=device,
        )
        self._lock = Lock()

    def offsets(self, text: str) -> list[tuple[int, int]]:
        offsets: list[tuple[int, int]] = self._tokenizer(
            text, add_special_tokens=False, truncation=False, return_offsets_mapping=True
        )["offset_mapping"]
        return offsets

    def _encode(self, texts: list[str]) -> Any:
        with self._lock:
            result = self._model.encode(
                texts, batch_size=16, convert_to_numpy=True, show_progress_bar=False, prompt=""
            )
        vectors = self._numpy.asarray(result, dtype="<f4", order="C")
        if vectors.shape != (len(texts), BGE_WIDTH) or not self._numpy.isfinite(vectors).all():
            raise ValueError("invalid BGE-M3 embeddings")
        return vectors

    def passage_bytes(self, texts: list[str]) -> bytes:
        data: bytes = self._encode(texts).tobytes()
        return data

    def score(self, question: str, passages: PassageVectors) -> list[float]:
        query = self._encode([question])[0]
        vectors = self._numpy.frombuffer(passages.data, dtype="<f4").reshape(-1, BGE_WIDTH)
        scores: list[float] = (vectors @ query).tolist()
        return scores


def build_vector_files(
    documents: Iterable[tuple[str, str]], encoder: Encoder
) -> tuple[dict[str, bytes], dict[str, Any]]:
    ids = []
    ordinals = []
    chunks = []
    for pid, text in documents:
        passages = passage_chunks(text, encoder.offsets(text))
        if not passages:
            raise ValueError(f"no dense passage chunks for {pid}")
        for ordinal, passage in enumerate(passages):
            ids.append(pid)
            ordinals.append(ordinal)
            chunks.append(passage)
    data = encoder.passage_bytes(chunks) if chunks else b""
    files, metadata = vector_files(data, BGE_WIDTH, ids, ordinals)
    return files, bge_configuration(getattr(encoder, "weights_sha256", None)) | metadata


def load_vectors(
    directory: Path,
    metadata: dict[str, Any],
    expected_ids: Iterable[str],
    *,
    prefix: str = "",
    weights_sha256: str | None = None,
) -> PassageVectors:
    configuration = bge_configuration(weights_sha256) | {"layout": VECTOR_LAYOUT}
    if any(metadata.get(k) != v for k, v in configuration.items()):
        raise ValueError("unsupported dense vector configuration")
    shape = metadata.get("shape")
    if (
        not isinstance(shape, list)
        or len(shape) != 2
        or type(shape[0]) is not int
        or shape[0] < 0
        or shape[1] != BGE_WIDTH
    ):
        raise ValueError("invalid dense vector shape")
    count = shape[0]
    hashes = metadata.get("files")
    if not isinstance(hashes, dict) or set(hashes) != {"passages.f32", "chunks.jsonl"}:
        raise ValueError("invalid dense vector file manifest")
    files = {name: (directory / f"{prefix}{name}").read_bytes() for name in hashes}
    for name, content in files.items():
        if sha256_hex(content) != hashes[name]:
            raise ValueError(f"dense vector checksum mismatch: {prefix}{name}")
    chunks = files["chunks.jsonl"].splitlines()
    data = files["passages.f32"]
    if len(chunks) != count or len(data) != count * BGE_WIDTH * 4:
        raise ValueError("dense vector files do not match their shape")
    ids = []
    ordinals: dict[str, int] = {}
    for index, line in enumerate(chunks):
        row = json.loads(line)
        pid = row.get("provision_version_id") if isinstance(row, dict) else None
        if not isinstance(pid, str) or row != {
            "row": index,
            "provision_version_id": pid,
            "chunk": ordinals.get(pid, 0),
        }:
            raise ValueError("invalid dense chunk identity")
        ordinals[pid] = ordinals.get(pid, 0) + 1
        ids.append(pid)
    if ordinals.keys() != set(expected_ids):
        raise ValueError("dense chunk provisions do not match the index scope")
    return PassageVectors(data, tuple(ids))


def build_corpus_vectors(corpus: Path, output: Path, encoder: Encoder) -> dict[str, Any]:
    _, provisions = read_index_provisions(corpus)
    documents = sorted(
        (pid, search_copy(release_index_text(row))) for pid, row in provisions.items()
    )
    files, metadata = build_vector_files(documents, encoder)
    metadata.update(
        corpus_manifest_sha256=sha256_hex((corpus / "manifest.json").read_bytes()),
        index_shape=RELEASE_INDEX_SHAPE,
    )
    write_new_directory(output, files | {"metadata.json": json_line(metadata)})
    return metadata


def load_corpus_vectors(
    corpus: Path,
    directory: Path,
    ids: Iterable[str],
    *,
    weights_sha256: str | None = None,
) -> tuple[PassageVectors, str]:
    manifest_bytes = (directory / "metadata.json").read_bytes()
    metadata = json.loads(manifest_bytes)
    if not isinstance(metadata, dict):
        raise ValueError("invalid dense corpus vector manifest")
    if metadata.get("corpus_manifest_sha256") != sha256_hex(
        (corpus / "manifest.json").read_bytes()
    ):
        raise ValueError("dense vectors belong to a different corpus")
    if metadata.get("index_shape") != RELEASE_INDEX_SHAPE:
        raise ValueError("dense vectors use an older index shape; rerun build-vectors")
    vectors = load_vectors(directory, metadata, ids, weights_sha256=weights_sha256)
    return vectors, sha256_hex(manifest_bytes)


@dataclass(frozen=True)
class DenseIndex:
    passages: PassageVectors
    locators: Mapping[str, str]
    encoder: Encoder

    def search(
        self,
        question: str,
        top_k: int,
        *,
        journey: str | None = None,
        checkpoint: Callable[[], None] | None = None,
    ) -> list[Hit]:
        if not self.passages.ids:
            return []
        allowed = journey_provision_ids(journey, self.locators)
        if checkpoint is not None:
            checkpoint()
        scores = self.encoder.score(question, self.passages)
        if checkpoint is not None:
            checkpoint()
        ranked = top_chunk_scores(self.passages.ids, scores, top_k, allowed)
        return [
            Hit(rank, pid, self.locators[pid], score)
            for rank, (pid, score) in enumerate(ranked, start=1)
        ]


def retrieval_revision(mode: str, bm25_revision: str) -> str:
    if mode == "bm25":
        return bm25_revision
    dense_revision = f"bge-m3-v1-{BGE_SPEC.revision}"
    if mode == "dense":
        return f"dense-{dense_revision}"
    if mode == "hybrid":
        return f"hybrid-rrf{RRF_CONSTANT}-depth{RRF_DEPTH}-{bm25_revision}-{dense_revision}"
    raise ValueError(f"unsupported retriever: {mode}")


def search_ranked(
    lexical: Bm25Index | None,
    dense: DenseIndex | None,
    mode: str,
    question: str,
    top_k: int,
    *,
    journey: str | None = None,
    input_locale: str | None = None,
    round_scores: bool = False,
    checkpoint: Callable[[], None] | None = None,
) -> list[Hit]:
    if mode not in RETRIEVERS:
        raise ValueError(f"unsupported retriever: {mode}")
    if mode == "bm25":
        if lexical is None:
            return []
        return lexical.search(
            question,
            top_k,
            journey=journey,
            checkpoint=checkpoint,
            input_locale=input_locale,
            round_scores=round_scores,
        )
    if dense is None:
        raise ValueError(f"{mode} retrieval requires dense vectors")
    if mode == "dense" or lexical is None:
        return dense.search(question, top_k, journey=journey, checkpoint=checkpoint)
    # RRF scores depend on each original rank. Scoping first would change those scores.
    allowed = journey_provision_ids(journey, chain(lexical.provision_ids, dense.locators))
    depth = max(top_k, RRF_DEPTH)
    dense_hits = dense.search(question, depth, checkpoint=checkpoint)
    lexical_hits = lexical.search(
        question,
        depth,
        checkpoint=checkpoint,
        input_locale=input_locale,
        round_scores=False,
    )
    fused = fused_scores(
        (hit.provision_version_id for hit in lexical_hits),
        (hit.provision_version_id for hit in dense_hits),
    )
    if allowed is not None:
        fused = [(pid, score) for pid, score in fused if pid in allowed]
    locators = {hit.provision_version_id: hit.article_locator for hit in lexical_hits + dense_hits}
    return [
        Hit(rank, pid, locators[pid], score)
        for rank, (pid, score) in enumerate(fused[:top_k], start=1)
    ]
