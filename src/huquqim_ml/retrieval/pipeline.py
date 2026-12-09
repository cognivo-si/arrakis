"""Shared candidate retrieval for Analyze, offline evaluation and CLI generation."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from huquqim_ml.retrieval.bm25 import Bm25Index, Hit
from huquqim_ml.retrieval.dense import DenseIndex, search_ranked
from huquqim_ml.retrieval.glossary import expand_query
from huquqim_ml.retrieval.rerank import Reranker, rerank


@dataclass(frozen=True)
class Retriever:
    lexical: Bm25Index | None
    dense: DenseIndex | None = None
    reranker: Reranker | None = None
    expansion: bool = False
    mode: str = "bm25"
    provisions: Mapping[str, Mapping[str, Any]] | None = None

    def search(
        self,
        query: str,
        *,
        journey: str | None = None,
        input_locale: str | None = None,
        depth: int | None = None,
        top_k: int,
        checkpoint: Callable[[], None] | None = None,
    ) -> list[Hit]:
        """Rank candidates in the requested scope, then optionally rerank the pool."""
        ranking_query = expand_query(query) if self.expansion else query
        hits = search_ranked(
            self.lexical,
            self.dense,
            self.mode,
            ranking_query,
            max(top_k, depth or top_k) if self.reranker else top_k,
            journey=journey,
            input_locale=input_locale,
            checkpoint=checkpoint,
        )
        if self.reranker is not None and hits:
            if self.provisions is None:
                raise ValueError("reranking requires the original provision text")
            hits = rerank(hits, query, self.provisions, self.reranker)
        return hits[:top_k]
