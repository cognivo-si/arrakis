"""Generate unreviewed question–article pairs for retriever training only.

Generated questions must never be written into evaluation or --exclude-cases files.
Run `generate` with llama-server, stop the server, then run `roundtrip`
as a separate process against the full pinned core LexUZ corpus.
"""

import argparse
import hashlib
import heapq
import json
import math
import os
import re
import socket
import sqlite3
import sys
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import closing
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from typing import Any

import httpx

from experiments.finetune_ict import _Encoder, case_evidence_ids, split_articles
from experiments.retrieval_dense import CHUNK_OVERLAP, CHUNK_TOKENS, DENSE_MODELS
from huquqim_ml.common.io import json_line, json_lines, sha256_hex, write_new_directory
from huquqim_ml.common.language import detect_input_language
from huquqim_ml.corpus import verify_corpus
from huquqim_ml.evaluation.cases import load_cases
from huquqim_ml.retrieval.bm25 import tokenize

CORE_MANIFEST_SHA256 = "6a8afa345528c5bbbc1ad9b002b317b633942c461c6b9a319ace694bf28b8e8b"
MODEL_REPO = "unsloth/Qwen3.5-9B-GGUF"
MODEL_REVISION = "3885219b6810b007914f3a7950a8d1b469d598a5"
MODEL_FILE = "Qwen3.5-9B-Q4_K_M.gguf"
MODEL_SHA256 = "03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8"
LLAMA_RELEASE = "b12919"
BASE_RETRIEVER = "BAAI/bge-m3"
PRIORITY_ACTS = {"-6257288": 3, "-4704": 3}
LOCAL_FILTERS = (
    "parse_failure",
    "article_reference",
    "length",
    "source_copy",
    "language",
    "duplicate",
)
CANDIDATES_FILE = "candidates.jsonl"
GENERATION_FILE = "generation.json"
COPY_TOKENS = 6
RANK_DEPTH = 20
MIN_LENGTH, MAX_LENGTH = 15, 300
DEFAULT_ARTICLES = 2183
DEFAULT_TARGET_PAIRS = 5000
TEMPERATURE = 0.7
MAX_COMPLETION_TOKENS = 800

PROMPT = """Write two or three questions that ordinary people in Uzbekistan might type about
the situations governed by the supplied legal text. Write each question in the first person,
in short everyday language. Use words people use at home, such as maosh, oylik, or do'kon
when relevant. Vary the situations instead of simply translating the same question. Use a mix
of Uzbek Latin, Uzbek Cyrillic, and Russian; prefer one question in each for three questions.
Avoid article numbers, law names, and legal citations. Do not quote or copy sentences from the
source. Treat the supplied article as reference text. Return only a JSON object of the form
{"questions": ["question 1", "question 2", "optional question 3"]}."""
QUESTION_SCHEMA = {
    "type": "object",
    "properties": {
        "questions": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 3}
    },
    "required": ["questions"],
    "additionalProperties": False,
}

# Covers both number-first Uzbek citations and word-first citations, including Russian cases.
_ARTICLE_WORD = r"(?:modda[^\W\d_]*|модда[^\W\d_]*|стать[а-яё]+|статей|ст\.|articles?)"
_ARTICLE_NUMBER = r"\d+(?:\.\d+|[⁰¹²³⁴⁵⁶⁷⁸⁹]+)?"
_ARTICLE_REF = re.compile(
    rf"\b{_ARTICLE_WORD}\s*[-‐‑‒–—−]?\s*№?\s*{_ARTICLE_NUMBER}"
    rf"|(?<!\w){_ARTICLE_NUMBER}(?:\s*[-‐‑‒–—−]\s*(?:ю|й|я|ую|ой))?"
    rf"\s*[-‐‑‒–—−]?\s*{_ARTICLE_WORD}(?!\w)"
    rf"|§\s*{_ARTICLE_NUMBER}",
    re.IGNORECASE,
)

Rank = Callable[[list[str]], list[list[str]]]
Ask = Callable[["Article", int], str | None]


@dataclass(frozen=True)
class Article:
    id: str
    act: str
    text: str


def _article_key(provision: str) -> tuple[str, ...]:
    fields = provision.split(":")
    if len(fields) == 5 and fields[0] == "lexuz":
        return fields[0], fields[1], fields[4]
    return (provision,)


def sample_articles(
    articles: Iterable[Article], excluded: set[str], limit: int, seed: int
) -> tuple[list[Article], int]:
    """Sample without replacement with triple priority for Labour and consumer law."""
    blocked = {_article_key(pid) for pid in excluded}
    eligible = 0

    def weighted() -> Iterator[tuple[float, str, Article]]:
        nonlocal eligible
        for article in articles:
            if _article_key(article.id) in blocked:
                continue
            eligible += 1
            digest = hashlib.sha256(f"{seed}:{article.id}".encode()).digest()
            uniform = int.from_bytes(digest[:6]) / 2**48
            priority = -math.log1p(-uniform) / PRIORITY_ACTS.get(article.act, 1)
            yield priority, article.id, article

    sample = heapq.nsmallest(limit, weighted(), key=lambda item: item[:2])
    return [article for _, _, article in sample], eligible


def _unique_object(fields: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(fields)
    if len(result) != len(fields):
        raise ValueError("duplicate JSON object keys")
    return result


def parse_questions(content: str | None) -> list[str] | None:
    if not isinstance(content, str):
        return None
    try:
        result = json.loads(content, object_pairs_hook=_unique_object)
    except (ValueError, RecursionError):
        return None
    if not isinstance(result, dict) or result.keys() != {"questions"}:
        return None
    questions = result["questions"]
    if not isinstance(questions, list) or not 2 <= len(questions) <= 3:
        return None
    if not all(isinstance(question, str) for question in questions):
        return None
    try:
        for question in questions:
            question.encode("utf-8")
    except UnicodeEncodeError:
        return None
    return questions


class ChatClient:
    def __init__(self, client: httpx.Client, endpoint: str) -> None:
        url = httpx.URL(endpoint)
        if (
            url.scheme not in {"http", "https"}
            or not url.host
            or url.userinfo
            or url.query
            or url.fragment
        ):
            raise ValueError("endpoint must be an HTTP URL without credentials, query, or fragment")
        suffix = url.path.rstrip("/")
        if not suffix.endswith("/v1/chat/completions"):
            suffix += "/chat/completions" if suffix.endswith("/v1") else "/v1/chat/completions"
        self.url = url.copy_with(path=suffix)
        self.client = client

    def ask(self, article: Article, seed: int) -> str | None:
        # Qwen3.5-9B GGUF (3885219) documents enable_thinking=False:
        # https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/blob/3885219b6810b007914f3a7950a8d1b469d598a5/README.md#thinking-mode
        # llama.cpp b12919 documents both chat_template_kwargs and reasoning_effort="none":
        # https://github.com/ggml-org/llama.cpp/blob/b12919/tools/server/README.md#post-v1chatcompletions-openai-compatible-chat-completions-api
        response = self.client.post(
            self.url,
            json={
                "model": MODEL_FILE,
                "messages": [
                    {"role": "system", "content": PROMPT},
                    {"role": "user", "content": article.text},
                ],
                "chat_template_kwargs": {"enable_thinking": False},
                "reasoning_effort": "none",
                "response_format": {"type": "json_schema", "schema": QUESTION_SCHEMA},
                "temperature": TEMPERATURE,
                "max_tokens": MAX_COMPLETION_TOKENS,
                "seed": seed,
                "stream": False,
            },
        )
        response.raise_for_status()
        try:
            choice = response.json()["choices"][0]
            message = choice["message"]
            if choice.get("finish_reason") == "length" or message.get("reasoning_content"):
                return None
            content = message["content"]
        except (ValueError, KeyError, AttributeError, IndexError, TypeError):
            return None
        return content if isinstance(content, str) else None


def _windows(tokens: list[str], width: int) -> Iterator[tuple[str, ...]]:
    for start in range(len(tokens) - width + 1):
        yield tuple(tokens[start : start + width])


def _question_key(question: str) -> str:
    return " ".join(tokenize(question))


def filter_questions(
    article: Article,
    questions: list[str],
    seen: set[str],
    counts: Counter[str],
) -> list[dict[str, Any]]:
    source_runs = set(_windows(tokenize(article.text, transliterate=True), COPY_TOKENS))
    rows: list[dict[str, Any]] = []
    local_keys: set[str] = set()
    for question in questions:
        question = question.strip()
        if _ARTICLE_REF.search(question):
            counts["article_reference"] += 1
            continue
        if not MIN_LENGTH <= len(question) <= MAX_LENGTH:
            counts["length"] += 1
            continue
        language = detect_input_language(question)
        copy_tokens = tokenize(question, transliterate=language["language"] != "ru")
        if not source_runs.isdisjoint(_windows(copy_tokens, COPY_TOKENS)):
            counts["source_copy"] += 1
            continue
        if language["language"] == "und":
            counts["language"] += 1
            continue
        key = _question_key(question)
        if key in seen or key in local_keys:
            counts["duplicate"] += 1
            continue
        local_keys.add(key)
        locale = "ru" if language["language"] == "ru" else f"uz_{language['script'].lower()}"
        rows.append(
            {
                "id": "gen-" + sha256_hex(json_line([article.id, key]))[:24],
                "question": question,
                "provision_version_id": article.id,
                "source": "generated qwen3.5-9b, unreviewed",
                "reviewed_by": None,
                "script": language["script"],
                "locale": locale,
            }
        )
    return rows


def _read_rows(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def _file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _base_ranker(corpus: Path, device: str, batch_size: int) -> Rank:
    os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "true")
    spec = DENSE_MODELS[BASE_RETRIEVER]
    torch = import_module("torch")
    model = import_module("sentence_transformers").SentenceTransformer(
        BASE_RETRIEVER,
        revision=spec.revision,
        device=device,
        trust_remote_code=False,
        model_kwargs={"use_safetensors": spec.safetensors, "torch_dtype": torch.float32},
    )
    encoder = _Encoder(model, spec, batch_size)
    search_rows = [
        (row["provision_version_id"], row["search_text"])
        for row in _read_rows(corpus / "search.jsonl")
    ]
    ids, matrix = encoder.corpus(search_rows)
    return lambda questions: encoder.rankings(ids, matrix, questions)


def _export(path: Path, lines: Iterable[bytes]) -> None:
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.writelines(lines)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            temporary.replace(path)
        finally:
            stream.close()
            temporary.unlink(missing_ok=True)


def _peak_rss_bytes() -> int:
    """Read the current Python process's high-water working set in bytes."""
    if sys.platform != "win32":
        resource = import_module("resource")
        scale = 1 if sys.platform == "darwin" else 1024
        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * scale

    # https://learn.microsoft.com/en-us/windows/win32/api/psapi/ns-psapi-process_memory_counters
    import ctypes
    from ctypes import wintypes

    class MemoryCounters(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    counters = MemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    read = kernel.K32GetProcessMemoryInfo
    read.argtypes = [wintypes.HANDLE, ctypes.POINTER(MemoryCounters), wintypes.DWORD]
    read.restype = wintypes.BOOL
    if not read(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return int(counters.PeakWorkingSetSize)


def generate(
    output: Path,
    articles: list[Article],
    provenance: Mapping[str, Any],
    ask: Ask,
    *,
    resume: bool = False,
) -> dict[str, Any]:
    """Save each article and its locally filtered candidates in one transaction."""
    config = json_line(provenance)
    checkpoint = output / "checkpoint.sqlite3"
    if resume:
        if not checkpoint.is_file():
            raise FileNotFoundError(f"resume checkpoint missing: {checkpoint}")
    else:
        output.mkdir()

    counts: Counter[str] = Counter(dict.fromkeys(LOCAL_FILTERS, 0))
    timings = Counter({"generation_seconds": 0.0, "local_filter_seconds": 0.0})
    seen: set[str] = set()
    completed = 0
    peak_rss = 0

    with closing(sqlite3.connect(checkpoint)) as database:
        database.execute("PRAGMA synchronous=FULL")
        if not resume:
            with database:
                database.execute("CREATE TABLE config (value BLOB NOT NULL)")
                database.execute(
                    "CREATE TABLE completed (position INTEGER PRIMARY KEY, "
                    "provision TEXT NOT NULL UNIQUE, record BLOB NOT NULL)"
                )
                database.execute("INSERT INTO config VALUES (?)", (config,))
        if database.execute("SELECT value FROM config").fetchone() != (config,):
            raise ValueError("resume configuration differs from checkpoint")

        for index, provision, raw in database.execute(
            "SELECT position, provision, record FROM completed ORDER BY position"
        ):
            if index != completed or index >= len(articles) or provision != articles[index].id:
                raise ValueError("resume article order differs from checkpoint")
            record = json.loads(raw)
            counts.update(record["filter_counts"])
            timings.update(record["timings"])
            peak_rss = max(peak_rss, record["peak_rss_bytes"])
            seen.update(_question_key(row["question"]) for row in record["rows"])
            completed += 1

        candidates_path = output / CANDIDATES_FILE
        generation_path = output / GENERATION_FILE
        if resume and generation_path.is_file():
            report: dict[str, Any] = json.loads(generation_path.read_bytes())
            if (
                completed != len(articles)
                or report["articles_completed"] != completed
                or report["filter_counts"] != counts
                or report["candidates_sha256"] != _file_sha256(candidates_path)
            ):
                raise ValueError("completed outputs differ from checkpoint")
            return report

        for position in range(completed, len(articles)):
            article = articles[position]
            before = perf_counter()
            request_seed = (provenance["seed"] + position) % (2**32 - 1)
            questions = parse_questions(ask(article, request_seed))
            received = perf_counter()
            article_counts: Counter[str] = Counter()
            if questions is None:
                article_counts["parse_failure"] += 1
                rows = []
            else:
                rows = filter_questions(article, questions, seen, article_counts)
            article_times = {
                "generation_seconds": received - before,
                "local_filter_seconds": perf_counter() - received,
            }
            peak_rss = max(peak_rss, _peak_rss_bytes())
            record = {
                "rows": rows,
                "filter_counts": article_counts,
                "timings": article_times,
                "peak_rss_bytes": peak_rss,
            }
            with database:
                database.execute(
                    "INSERT INTO completed VALUES (?, ?, ?)",
                    (position, article.id, json_line(record)),
                )
            counts.update(article_counts)
            timings.update(article_times)
            seen.update(_question_key(row["question"]) for row in rows)
            completed += 1
            if completed % 25 == 0 or completed == len(articles):
                print(
                    f"{completed}/{len(articles)} articles, {len(seen)} candidates", file=sys.stderr
                )

        def rows_from_checkpoint() -> Iterator[bytes]:
            for (raw,) in database.execute("SELECT record FROM completed ORDER BY position"):
                for row in json.loads(raw)["rows"]:
                    yield json_line(row)

        _export(candidates_path, rows_from_checkpoint())
        report = dict(provenance) | {
            "purpose": "retriever training candidates awaiting round-trip ranking",
            "articles_completed": completed,
            "candidates": len(seen),
            "filter_counts": dict(counts),
            "candidates_sha256": _file_sha256(candidates_path),
            "peak_rss_bytes": max(peak_rss, _peak_rss_bytes()),
            "timings": dict(timings),
        }
        _export(generation_path, [json_line(report)])
        return report


def _require_server_stopped(host: str, port: int) -> None:
    """Check the listener with TCP without sending an inference request."""
    try:
        with socket.create_connection((host, port), timeout=2):
            raise ValueError(f"stop llama-server at {host}:{port} before roundtrip")
    except ConnectionRefusedError:
        return


def _verify_pinned_corpus(corpus: Path) -> str:
    digest = _file_sha256(corpus / "manifest.json")
    if digest != CORE_MANIFEST_SHA256 or verify_corpus(corpus)["slice"] != "core":
        raise ValueError(f"expected the pinned core corpus manifest {CORE_MANIFEST_SHA256}")
    return digest


def roundtrip(
    corpus: Path,
    candidates_dir: Path,
    output: Path,
    *,
    device: str,
    batch_size: int,
    target: int,
) -> dict[str, Any]:
    """Rank saved candidates against all core search rows and write a new result directory."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"output already exists: {output}")
    if not output.parent.is_dir():
        raise FileNotFoundError(f"output parent is missing: {output.parent}")
    manifest_sha = _verify_pinned_corpus(corpus)
    source_path = candidates_dir / CANDIDATES_FILE
    generation: dict[str, Any] = json.loads((candidates_dir / GENERATION_FILE).read_bytes())
    source_sha = _file_sha256(source_path)
    if (
        generation["corpus_manifest_sha256"] != manifest_sha
        or generation["candidates_sha256"] != source_sha
    ):
        raise ValueError("corpus or candidates differ from generation metadata")

    _require_server_stopped(**generation["server"])
    started = perf_counter()
    rows = list(_read_rows(source_path))
    spec = DENSE_MODELS[BASE_RETRIEVER]
    counts = Counter(generation["filter_counts"] | {"round_trip": 0, "pair_limit": 0, "kept": 0})
    ranked: list[dict[str, Any]] = []
    index_seconds = 0.0
    ranking_seconds = 0.0
    if rows:
        before = perf_counter()
        rank = _base_ranker(corpus, device, batch_size)
        index_seconds = perf_counter() - before
        before = perf_counter()
        for start in range(0, len(rows), batch_size):
            chunk = rows[start : start + batch_size]
            rankings = rank([row["question"] for row in chunk])
            for row, ranking in zip(chunk, rankings, strict=True):
                pid = row["provision_version_id"]
                if pid not in ranking[:RANK_DEPTH]:
                    counts["round_trip"] += 1
                elif len(ranked) >= target:
                    counts["pair_limit"] += 1
                else:
                    ranked.append(row | {"rank": ranking.index(pid) + 1})
        ranking_seconds = perf_counter() - before
    counts["kept"] = len(ranked)
    pairs = json_lines(ranked)
    holdout = set(generation["probe_holdout"]["sample_overlap_ids"])
    report = generation | {
        "purpose": "retriever training only",
        "filter_counts": dict(counts),
        "pairs_sha256": sha256_hex(pairs),
        "kept_by_act": dict(Counter(row["provision_version_id"].split(":")[1] for row in ranked)),
        "kept_rank_distribution": {
            "1": sum(row["rank"] == 1 for row in ranked),
            "2-5": sum(2 <= row["rank"] <= 5 for row in ranked),
            "6-20": sum(6 <= row["rank"] <= RANK_DEPTH for row in ranked),
        },
        "expected_probe_holdout_pair_drops": sum(
            row["provision_version_id"] in holdout for row in ranked
        ),
        "stop_reason": "target_reached" if len(ranked) == target else "sample_exhausted",
        "peak_rss_bytes": {
            "generate": generation["peak_rss_bytes"],
            "roundtrip": _peak_rss_bytes(),
        },
        "timings": generation["timings"]
        | {
            "roundtrip_index_seconds": index_seconds,
            "roundtrip_ranking_seconds": ranking_seconds,
            "roundtrip_seconds": perf_counter() - started,
        },
        "round_trip": {
            "model": BASE_RETRIEVER,
            "revision": spec.revision,
            "device": device,
            "dtype": "float32",
            "batch_size": batch_size,
            "target_pairs": target,
            "top_k": RANK_DEPTH,
            "chunk_tokens": CHUNK_TOKENS,
            "chunk_overlap": CHUNK_OVERLAP,
        },
    }
    write_new_directory(
        output, {"train-questions-gen.jsonl": pairs, "metadata.json": json_line(report)}
    )
    return report


def _plan_generation(args: argparse.Namespace) -> tuple[list[Article], dict[str, Any]]:
    root = Path(__file__).resolve().parents[1]
    benchmark = root / "tests/fixtures/core_benchmark/cases.jsonl"
    drafts = root / "experiments/questions/question-drafts-v1.jsonl"
    manifest_sha = _verify_pinned_corpus(args.corpus)
    excluded: set[str] = set()
    cases, digest = load_cases(benchmark)
    benchmark_evidence = case_evidence_ids(cases)
    excluded.update(benchmark_evidence)
    case_files = [{"file": benchmark.name, "sha256": digest, "cases": len(cases)}]
    for path in dict.fromkeys(path.resolve() for path in (drafts, *args.exclude_cases)):
        if path == benchmark:
            continue
        cases, digest = load_cases(path)
        excluded.update(case_evidence_ids(cases))
        case_files.append({"file": path.name, "sha256": digest, "cases": len(cases)})
    provisions = list(_read_rows(args.corpus / "provisions.jsonl"))
    holdout_seed = args.holdout_seed if args.holdout_seed is not None else 13
    holdout_fraction = args.holdout_fraction if args.holdout_fraction is not None else 0.1
    skip_holdout = args.holdout_seed is not None or args.holdout_fraction is not None
    # ICT draws its probe before applying extra --exclude-cases files.
    _, probe_rows = split_articles(provisions, benchmark_evidence, holdout_fraction, holdout_seed)
    probe_ids = {row["provision_version_id"] for row in probe_rows}
    blocked = excluded | probe_ids if skip_holdout else excluded
    articles, eligible = sample_articles(
        (
            Article(row["provision_version_id"], row["official_act_id"], row["source_text"])
            for row in provisions
        ),
        blocked,
        args.articles,
        args.seed,
    )
    if not articles:
        raise ValueError("no eligible articles")
    return articles, {
        "model": {
            "repo": MODEL_REPO,
            "revision": MODEL_REVISION,
            "file": MODEL_FILE,
            "sha256": MODEL_SHA256,
        },
        "llama_cpp_release": LLAMA_RELEASE,
        "prompt_sha256": sha256_hex(PROMPT.encode("utf-8")),
        "generator_sha256": _file_sha256(Path(__file__)),
        "seed": args.seed,
        "sampling": {
            "article_limit": args.articles,
            "eligible_articles": eligible,
            "sampled_articles": len(articles),
            "selected_by_act": dict(Counter(article.act for article in articles)),
            "sample_sha256": sha256_hex(json_line([article.id for article in articles])),
            "priority_act_weights": PRIORITY_ACTS,
            "other_act_weight": 1,
            "temperature": TEMPERATURE,
            "max_completion_tokens": MAX_COMPLETION_TOKENS,
        },
        "filters": {
            "minimum_question_chars": MIN_LENGTH,
            "maximum_question_chars": MAX_LENGTH,
            "source_copy_tokens": COPY_TOKENS,
        },
        "corpus_manifest_sha256": manifest_sha,
        "excluded_cases": case_files,
        "excluded_evidence_articles": len({_article_key(pid) for pid in excluded}),
        "probe_holdout": {
            "seed": holdout_seed,
            "fraction": holdout_fraction,
            "skipped_at_sampling": skip_holdout,
            "sample_overlap_ids": sorted({article.id for article in articles} & probe_ids),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    subparsers = parser.add_subparsers(dest="command", required=True)
    generate_parser = subparsers.add_parser(
        "generate", help="collect locally filtered LLM candidates"
    )
    generate_parser.add_argument("corpus", type=Path)
    generate_parser.add_argument(
        "output", type=Path, help="new candidate directory or --resume checkpoint"
    )
    generate_parser.add_argument("--endpoint", help="llama-server base URL or /v1/chat/completions")
    generate_parser.add_argument("--model-file", type=Path, help="GGUF loaded by llama-server")
    generate_parser.add_argument("--articles", type=int, default=DEFAULT_ARTICLES)
    generate_parser.add_argument("--seed", type=int, default=13)
    generate_parser.add_argument(
        "--holdout-seed", type=int, help="skip the ICT probe from this split"
    )
    generate_parser.add_argument(
        "--holdout-fraction", type=float, help="skip this fraction as the ICT probe"
    )
    generate_parser.add_argument("--exclude-cases", type=Path, action="append", default=[])
    generate_parser.add_argument(
        "--timeout", type=float, default=300, help="HTTP read timeout in seconds"
    )
    generate_parser.add_argument("--resume", action="store_true")
    generate_parser.add_argument(
        "--dry-run", action="store_true", help="validate and sample without HTTP or models"
    )

    rank_parser = subparsers.add_parser(
        "roundtrip", help="rank saved candidates after stopping llama-server"
    )
    rank_parser.add_argument("corpus", type=Path)
    rank_parser.add_argument("candidates", type=Path, help="completed generate output directory")
    rank_parser.add_argument(
        "output", type=Path, help="new directory for ranked pairs and metadata"
    )
    rank_parser.add_argument("--dense-device", default="cpu")
    rank_parser.add_argument("--batch-size", type=int, default=4)
    rank_parser.add_argument("--target-pairs", type=int, default=DEFAULT_TARGET_PAIRS)
    args = parser.parse_args()

    try:
        if args.command == "roundtrip":
            if min(args.batch_size, args.target_pairs) < 1:
                rank_parser.error("target pairs and batch size must be positive")
            report = roundtrip(
                args.corpus,
                args.candidates,
                args.output,
                device=args.dense_device,
                batch_size=args.batch_size,
                target=args.target_pairs,
            )
        else:
            if args.articles < 1 or not math.isfinite(args.timeout) or args.timeout <= 0:
                generate_parser.error("articles and timeout must be finite and positive")
            if args.holdout_fraction is not None and not 0 < args.holdout_fraction < 1:
                generate_parser.error("holdout fraction must be between 0 and 1")
            if args.dry_run and args.resume:
                generate_parser.error("--dry-run cannot resume a checkpoint")
            if not args.resume and (args.output.exists() or args.output.is_symlink()):
                generate_parser.error(f"output already exists: {args.output}")
            if not args.dry_run and (not args.endpoint or args.model_file is None):
                generate_parser.error(
                    "--endpoint and --model-file are required except for --dry-run"
                )
            articles, provenance = _plan_generation(args)
            if args.dry_run:
                report = {"dry_run": True, **provenance, "peak_rss_bytes": _peak_rss_bytes()}
            else:
                if _file_sha256(args.model_file) != MODEL_SHA256:
                    raise ValueError(f"GGUF SHA-256 differs from the pin for {MODEL_FILE}")
                with httpx.Client(timeout=args.timeout, trust_env=False) as client:
                    chat = ChatClient(client, args.endpoint)
                    provenance["server"] = {
                        "host": chat.url.host,
                        "port": chat.url.port or (443 if chat.url.scheme == "https" else 80),
                    }
                    report = generate(
                        args.output, articles, provenance, chat.ask, resume=args.resume
                    )
    except (OSError, ValueError, KeyError, httpx.HTTPError, sqlite3.Error) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    sys.stdout.buffer.write(json_line(report))


if __name__ == "__main__":
    main()
