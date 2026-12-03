"""Okapi BM25 over a corpus's ``search.jsonl``.

The index is built in memory from a verified corpus directory, so every ranking
is tied to one corpus manifest. Scores use the Lucene IDF, which is never
negative, and ties are broken by ``provision_version_id`` so rankings are stable.
"""

import json
import math
import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from huquqim_ml.common.text import search_copy
from huquqim_ml.corpus import verify_corpus
from huquqim_ml.retrieval.analyzers import DEFAULT_ANALYZER, term_function
from huquqim_ml.retrieval.scopes import journey_provision_ids
from huquqim_ml.retrieval.transliteration import (
    transliterate_uzbek_cyrillic,
    use_index_transliteration,
    use_uzbek_transliteration,
)

K1 = 1.2
B = 0.75
BM25_VERSION = 2
DEFAULT_TOP_K = 8  # the Generate step receives at most 8 passages

# Letters and digits; an apostrophe inside a word keeps "to'lov" as one token.
_TOKEN = re.compile(r"[^\W_]+(?:'[^\W_]+)*")


def runtime_retrieval_revision(index_revision: str, version: int = BM25_VERSION) -> str:
    """Include query behavior in reports without changing the artifact identity."""
    return f"{index_revision}-query-v4" if version >= 2 else index_revision


def tokenize(text: str, *, transliterate: bool = False) -> list[str]:
    """Split normalized search text, optionally converting Uzbek Cyrillic to Latin."""
    normalized = search_copy(text)
    if transliterate:
        normalized = transliterate_uzbek_cyrillic(normalized)
    return _TOKEN.findall(normalized)


@dataclass(frozen=True)
class Hit:
    rank: int
    provision_version_id: str
    article_locator: str
    score: float


class Bm25Index:
    def __init__(
        self,
        documents: Mapping[str, str | Counter[str]],
        locators: dict[str, str] | None = None,
        corpus_manifest_sha256: str | None = None,
        analyzer: str = DEFAULT_ANALYZER,
        *,
        source_languages: Mapping[str, str] | None = None,
        version: int = BM25_VERSION,
    ) -> None:
        """Index search text or restore previously analyzed term frequencies."""
        if not documents:
            raise ValueError("cannot index an empty corpus")
        self.corpus_manifest_sha256 = corpus_manifest_sha256
        self.analyzer = analyzer
        self.revision = runtime_retrieval_revision(f"bm25-v{version}-{analyzer}", version)
        self._transliterate = version >= 2
        self._term = term_function(analyzer)
        self._locators = locators or {}
        languages = source_languages or {}
        self._terms = {
            pid: (
                Counter(
                    self._analyze(
                        value,
                        transliterate=self._transliterate
                        and use_index_transliteration(value, languages.get(pid)),
                    )
                )
                if isinstance(value, str)
                else value.copy()
            )
            for pid, value in documents.items()
        }
        self._lengths = {pid: sum(terms.values()) for pid, terms in self._terms.items()}
        self._average_length = sum(self._lengths.values()) / len(self._lengths)
        frequency: Counter[str] = Counter()
        for terms in self._terms.values():
            frequency.update(terms.keys())
        count = len(self._terms)
        self._idf = {
            term: math.log(1 + (count - n + 0.5) / (n + 0.5)) for term, n in frequency.items()
        }

    @classmethod
    def from_corpus(cls, directory: Path, analyzer: str = DEFAULT_ANALYZER) -> "Bm25Index":
        """Verify the corpus at ``directory`` against its manifest, then index it."""
        verify_corpus(directory)
        searches = _read_jsonl(directory / "search.jsonl")
        provisions = _read_jsonl(directory / "provisions.jsonl")
        return cls(
            {row["provision_version_id"]: row["search_text"] for row in searches},
            {row["provision_version_id"]: row["article_locator"] for row in provisions},
            sha256((directory / "manifest.json").read_bytes()).hexdigest(),
            analyzer,
            source_languages={
                row["provision_version_id"]: row["source_language"] for row in provisions
            },
        )

    @property
    def provision_ids(self) -> Iterable[str]:
        return self._terms.keys()

    def _analyze(self, text: str, *, transliterate: bool) -> list[str]:
        return [self._term(token) for token in tokenize(text, transliterate=transliterate)]

    def search(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        *,
        round_scores: bool = True,
        checkpoint: Callable[[], None] | None = None,
        input_locale: str | None = None,
        journey: str | None = None,
    ) -> list[Hit]:
        """Rank by full precision and retry original tokens when transliteration finds no matches.

        A journey limits eligible candidates while keeping corpus-wide BM25 statistics.
        By default display scores rounded to six decimal places.
        """
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        allowed = journey_provision_ids(journey, self._terms)
        transliterate = self._transliterate and use_uzbek_transliteration(query, input_locale)
        analyzed_query = self._analyze(query, transliterate=transliterate)
        query_terms = [term for term in dict.fromkeys(analyzed_query) if term in self._idf]
        if transliterate and (
            not query_terms
            or (
                allowed is not None
                and all(self._terms[pid].keys().isdisjoint(query_terms) for pid in allowed)
            )
        ):
            original = self._analyze(query, transliterate=False)
            query_terms = [term for term in dict.fromkeys(original) if term in self._idf]
        if not query_terms:
            return []
        scores: dict[str, float] = {}
        for position, (pid, terms) in enumerate(self._terms.items()):
            if checkpoint is not None and position % 128 == 0:
                checkpoint()
            if allowed is not None and pid not in allowed:
                continue
            norm = K1 * (1 - B + B * self._lengths[pid] / self._average_length)
            score = sum(
                self._idf[term] * terms[term] * (K1 + 1) / (terms[term] + norm)
                for term in query_terms
                if term in terms
            )
            if score > 0:
                scores[pid] = score
        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:top_k]
        return [
            Hit(rank, pid, self._locators.get(pid, ""), round(score, 6) if round_scores else score)
            for rank, (pid, score) in enumerate(ranked, start=1)
        ]


def _read_jsonl(path: Path) -> list[dict[str, str]]:
    return [json.loads(line) for line in path.read_bytes().splitlines()]
