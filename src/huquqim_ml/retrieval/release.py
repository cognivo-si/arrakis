"""Build and read write-once retrieval artifacts from a contract-v2 evidence release."""

import errno
import json
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, cast

from jsonschema import Draft7Validator

from huquqim_ml.common.io import json_line, json_lines, sha256_hex, write_new_directory
from huquqim_ml.common.text import search_copy
from huquqim_ml.contracts import load_schema
from huquqim_ml.corpus.model import ProvisionRow
from huquqim_ml.corpus.release import (
    read_index_provisions,
    release_index_text,
    write_corpus_release,
)
from huquqim_ml.retrieval.analyzers import DEFAULT_ANALYZER, term_function
from huquqim_ml.retrieval.bm25 import (
    BM25_VERSION,
    K1,
    B,
    Bm25Index,
    Hit,
    runtime_retrieval_revision,
    tokenize,
)
from huquqim_ml.retrieval.dense import (
    BgeEncoder,
    DenseIndex,
    Encoder,
    build_vector_files,
    load_corpus_vectors,
    load_vectors,
    retrieval_revision,
)
from huquqim_ml.retrieval.glossary import GLOSSARY_VERSION
from huquqim_ml.retrieval.pipeline import Retriever
from huquqim_ml.retrieval.rerank import Reranker
from huquqim_ml.retrieval.transliteration import use_index_transliteration

_SCOPES = {"provisions.jsonl": "reviewed", "related_corpus.jsonl": "related"}
_REQUIRED = {"provisions.jsonl", "rules.jsonl", "channels.jsonl"}
_MANIFEST = Draft7Validator(load_schema("release_manifest"))
_PROVISION = Draft7Validator(load_schema("provision"))


def _validate(validator: Draft7Validator, record: object, location: str) -> None:
    error = next(validator.iter_errors(record), None)
    if error is not None:
        raise ValueError(f"{location} {error.json_path}: {error.message}")


def _configuration(analyzer: str, version: int = BM25_VERSION) -> dict[str, Any]:
    term_function(analyzer)
    return {
        "retrieval_revision": f"release-bm25-v{version}-{analyzer}",
        "analyzer": analyzer,
        "k1": K1,
        "b": B,
    }


def build_indexes(
    release: Path,
    output: Path,
    analyzer: str = DEFAULT_ANALYZER,
    *,
    dense_encoder: Encoder | None = None,
) -> dict[str, Any]:
    """Validate input bytes and package term counts separately for each evidence scope."""
    config = _configuration(analyzer)
    analyze_term = term_function(analyzer)
    manifest_bytes = (release / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    _validate(_MANIFEST, manifest, "release manifest")
    names = [entry["path"] for entry in manifest["files"]]
    if len(names) != len(set(names)) or not _REQUIRED.issubset(names):
        raise ValueError("missing or duplicate files in release manifest")

    records: dict[str, dict[str, Any]] = {"reviewed": {}, "related": {}}
    texts: dict[str, dict[str, str]] = {"reviewed": {}, "related": {}}
    seen: set[str] = set()
    for entry in manifest["files"]:
        name = entry["path"]
        content = (release / name).read_bytes()
        if sha256_hex(content) != entry["sha256"]:
            raise ValueError(f"release checksum mismatch: {name}")
        lines = content.splitlines()
        if len(lines) != entry["rows"]:
            raise ValueError(f"row count mismatch: {name}")
        scope = _SCOPES.get(name)
        if scope is None:
            continue  # Rules and channels are verified by hash; Go imports their contents.
        for number, line in enumerate(lines, 1):
            row = json.loads(line)
            _validate(_PROVISION, row, f"{name} line {number}")
            pid = row["provision_version_id"]
            if pid in seen or row["reviewed"] != (scope == "reviewed"):
                raise ValueError(f"duplicate or incorrectly scoped provision: {pid}")
            if sha256_hex(row["source_text"].encode("utf-8")) != row["source_text_sha256"]:
                raise ValueError(f"source text checksum mismatch: {pid}")
            seen.add(pid)
            text = release_index_text(cast(ProvisionRow, row))
            if dense_encoder is not None:
                texts[scope][pid] = search_copy(text)
            tokens = tokenize(
                text, transliterate=use_index_transliteration(text, row["source_language"])
            )
            records[scope][pid] = {
                "id": pid,
                "locator": row["article_locator"],
                "terms": Counter(analyze_term(token) for token in tokens),
            }
    files = {
        f"{scope}.jsonl": json_lines(rows[pid] for pid in sorted(rows))
        for scope, rows in records.items()
    }
    metadata = {
        "release_id": manifest["release_id"],
        "environment": manifest["environment"],
        "release_manifest_sha256": sha256_hex(manifest_bytes),
        "configuration": config,
        "indexes": {
            scope: {"rows": len(rows), "sha256": sha256_hex(files[f"{scope}.jsonl"])}
            for scope, rows in records.items()
        },
    }
    if dense_encoder is not None:
        dense_indexes = {}
        for scope, documents in texts.items():
            vector_files, entry = build_vector_files(sorted(documents.items()), dense_encoder)
            files.update({f"{scope}.{name}": content for name, content in vector_files.items()})
            dense_indexes[scope] = entry
        metadata["dense_indexes"] = dense_indexes
    files["manifest.json"] = json_line(metadata)
    try:
        write_new_directory(output, files)
    except OSError as error:
        # Concurrent identical builds can both succeed. Never replace an existing bundle.
        if error.errno not in (errno.EEXIST, errno.ENOTEMPTY) and not isinstance(
            error, FileExistsError
        ):
            raise
        if not output.is_dir() or output.is_symlink():
            raise
        if {p.name for p in output.iterdir()} != files.keys() or any(
            not (output / name).is_file() or (output / name).read_bytes() != content
            for name, content in files.items()
        ):
            raise FileExistsError(f"existing index differs: {output}") from None
    return metadata


@dataclass(frozen=True)
class ReleaseIndex:
    release_id: str
    revision: str
    ranker: Bm25Index | None
    dense_ranker: DenseIndex | None = None
    retriever: str = "bm25"
    # Append glossary legal terms to everyday questions before ranking (draft glossary).
    expansion: bool = False

    def search(
        self,
        question: str,
        top_k: int = 10,
        *,
        checkpoint: Callable[[], None] | None = None,
        journey: str | None = None,
    ) -> list[Hit]:
        if not 1 <= top_k <= 20:
            raise ValueError("top_k must be between 1 and 20")
        return Retriever(
            self.ranker, self.dense_ranker, expansion=self.expansion, mode=self.retriever
        ).search(
            question,
            top_k=top_k,
            checkpoint=checkpoint,
            journey=journey,
        )


def load_index(
    directory: Path,
    release_id: str,
    scope: str,
    *,
    expected_manifest_sha256: str | None = None,
    retriever: str = "bm25",
    model_dir: Path | None = None,
    dense_device: str = "cpu",
    expansion: bool = False,
) -> ReleaseIndex:
    """Load one scope after checking the selected release, revision, and artifact digest."""
    if scope not in _SCOPES.values():
        raise ValueError(f"unknown index scope: {scope}")
    manifest_bytes = (directory / "manifest.json").read_bytes()
    if expected_manifest_sha256 is not None:
        if not re.fullmatch(r"[0-9a-f]{64}", expected_manifest_sha256):
            raise ValueError("expected index manifest SHA-256 must be 64 lowercase hex digits")
        if sha256_hex(manifest_bytes) != expected_manifest_sha256:
            raise ValueError("index manifest checksum mismatch")
    manifest = json.loads(manifest_bytes)
    if manifest["release_id"] != release_id:
        raise ValueError("RELEASE_UNAVAILABLE: index does not serve the requested release")
    config = manifest["configuration"]
    analyzer = config["analyzer"]
    if config == _configuration(analyzer):
        version = BM25_VERSION
    elif config == _configuration(analyzer, version=1):
        version = 1
    else:
        raise ValueError("unsupported BM25 index configuration")
    content = (directory / f"{scope}.jsonl").read_bytes()
    entry = manifest["indexes"][scope]
    if sha256_hex(content) != entry["sha256"]:
        raise ValueError(f"index checksum mismatch: {scope}")
    terms: dict[str, Counter[str]] = {}
    locators: dict[str, str] = {}
    for line in content.splitlines():
        row = json.loads(line)
        terms[row["id"]] = Counter(row["terms"])
        locators[row["id"]] = row["locator"]
    if len(terms) != entry["rows"]:
        raise ValueError(f"index row count mismatch: {scope}")
    ranker = Bm25Index(terms, locators, analyzer=analyzer, version=version) if terms else None
    revision = retrieval_revision(
        retriever, runtime_retrieval_revision(config["retrieval_revision"], version)
    )
    dense = None
    if "dense_indexes" in manifest:
        dense_indexes = manifest["dense_indexes"]
        if (
            not isinstance(dense_indexes, dict)
            or set(dense_indexes) != set(_SCOPES.values())
            or not isinstance(dense_indexes[scope], dict)
        ):
            raise ValueError("invalid dense scope manifest")
        vectors = load_vectors(directory, dense_indexes[scope], locators, prefix=f"{scope}.")
        if retriever != "bm25":
            if model_dir is None:
                raise ValueError(f"{retriever} retrieval requires a local BGE-M3 model directory")
            dense = DenseIndex(vectors, locators, BgeEncoder(model_dir, dense_device))
    elif retriever != "bm25":
        raise ValueError(f"{retriever} retrieval requires a vector-enabled index package")
    if expansion:
        revision = f"{revision}-{GLOSSARY_VERSION}"
    return ReleaseIndex(release_id, revision, ranker, dense, retriever, expansion)


@dataclass(frozen=True)
class CorpusRetrieval:
    index: ReleaseIndex
    pipeline: Retriever
    provisions: dict[str, ProvisionRow]
    manifest_sha256: str
    vector_manifest_sha256: str | None


def load_corpus_retrieval(
    corpus: Path,
    analyzer: str = DEFAULT_ANALYZER,
    *,
    mode: str = "bm25",
    vectors: Path | None = None,
    model_dir: Path | None = None,
    device: str = "cpu",
    weights_sha256: str | None = None,
    reranker: Reranker | None = None,
    expansion: bool = False,
) -> CorpusRetrieval:
    """Package the same related-scope terms used by serving and open them for offline search."""
    manifest, provisions = read_index_provisions(corpus)
    digest = sha256_hex((corpus / "manifest.json").read_bytes())
    release_id = manifest.get("release_id", f"dev-{digest}")
    with TemporaryDirectory() as root:
        bundle = Path(root) / "release"
        if "release_id" in manifest:
            bundle = corpus
        else:
            write_corpus_release(bundle, release_id, provisions.values())
        packed = Path(root) / "index"
        build_indexes(bundle, packed, analyzer)
        lexical = load_index(packed, release_id, "related")

    dense = None
    vector_digest = None
    if mode != "bm25":
        if vectors is None or model_dir is None:
            raise ValueError(f"{mode} retrieval requires --vectors and --dense-model-dir")
        passages, vector_digest = load_corpus_vectors(
            corpus, vectors, provisions, weights_sha256=weights_sha256
        )
        locators = {pid: row["article_locator"] for pid, row in provisions.items()}
        encoder = BgeEncoder(model_dir, device, weights_sha256=weights_sha256)
        dense = DenseIndex(passages, locators, encoder)
    pipeline = Retriever(lexical.ranker, dense, reranker, expansion, mode, provisions)
    index = ReleaseIndex(
        release_id, retrieval_revision(mode, lexical.revision), lexical.ranker, dense, mode
    )
    return CorpusRetrieval(index, pipeline, provisions, digest, vector_digest)
