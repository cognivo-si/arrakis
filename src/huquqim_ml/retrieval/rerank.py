"""Optional cross-encoder reranking of retrieved provisions (offline evaluation only).

BM25, dense or hybrid search returns a candidate pool (``RERANK_DEPTH`` deep); a cross-
encoder then reads the question and each candidate together and reorders the pool. The
model is ``BAAI/bge-reranker-v2-m3`` at a pinned revision, loaded offline and accepted
only when its weight file matches the pinned SHA-256. Serving does not use it yet.
"""

import os
from collections.abc import Mapping, Sequence
from hashlib import file_digest
from importlib import import_module
from pathlib import Path
from threading import Lock
from typing import Any, Protocol

from huquqim_ml.common.text import excerpt
from huquqim_ml.retrieval.bm25 import Hit

RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
RERANK_REVISION = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
RERANK_WEIGHTS_SHA256 = "d9e3e081faff1eefb84019509b2f5558fd74c1a05a2c7db22f74174fcedb5286"
RERANK_DEPTH = 30
RERANK_MAX_TOKENS = 512
# A long article is scored on the excerpt that best matches the question.
RERANK_TEXT_CHARACTERS = 1500


class Reranker(Protocol):
    def scores(self, question: str, texts: list[str]) -> list[float]: ...


class CrossEncoderReranker:
    """The pinned local ``bge-reranker-v2-m3`` snapshot, offline."""

    def __init__(self, directory: Path, device: str = "cpu") -> None:
        directory = directory.resolve(strict=True)
        weights = directory / "model.safetensors"
        with weights.open("rb") as handle:
            digest = file_digest(handle, "sha256").hexdigest()
        if digest != RERANK_WEIGHTS_SHA256:
            raise ValueError("reranker model.safetensors SHA-256 mismatch")
        os.environ["HF_HUB_OFFLINE"] = "1"
        try:
            package = import_module("sentence_transformers")
        except ModuleNotFoundError as error:
            raise ValueError("reranking requires the dense extra") from error
        self._model = package.CrossEncoder(
            str(directory),
            max_length=RERANK_MAX_TOKENS,
            device=device,
            local_files_only=True,
            trust_remote_code=False,
            model_kwargs={"use_safetensors": True},
        )
        self._lock = Lock()

    def scores(self, question: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        with self._lock:
            result: Any = self._model.predict(
                [(question, text) for text in texts], batch_size=16, show_progress_bar=False
            )
        return [float(value) for value in result]


def rerank(
    hits: Sequence[Hit],
    question: str,
    provisions: Mapping[str, Mapping[str, Any]],
    reranker: Reranker,
) -> list[Hit]:
    """Reorder ``hits`` by cross-encoder score; ties keep the original rank."""
    texts = [_candidate_text(provisions[hit.provision_version_id], question) for hit in hits]
    scores = reranker.scores(question, texts)
    if len(scores) != len(hits):
        raise ValueError("reranker returned the wrong number of scores")
    order = sorted(range(len(hits)), key=lambda i: (-scores[i], hits[i].rank))
    return [
        Hit(rank, hits[i].provision_version_id, hits[i].article_locator, round(scores[i], 6))
        for rank, i in enumerate(order, start=1)
    ]


def _candidate_text(provision: Mapping[str, Any], question: str) -> str:
    text = provision["source_text"]
    if len(text) > RERANK_TEXT_CHARACTERS:
        text = excerpt(text, question, RERANK_TEXT_CHARACTERS)
    return f"{provision['act_title']}, {provision['article_locator']}. {text}"


def rerank_revision(depth: int) -> str:
    return f"rerank-bge-reranker-v2-m3-{RERANK_REVISION[:12]}-depth{depth}"
