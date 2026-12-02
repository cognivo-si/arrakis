"""Label-free domain adaptation of a dense retriever with the Inverse Cloze Task.

A pseudo-query is one sentence cut from a LexUZ article; its positive is the rest
of that article. In-batch negatives come from the other articles in the batch.
No benchmark question or label is used for training. Articles that are evidence
for any benchmark case are excluded from training and from the held-out probe.

The report compares the base and adapted model on (1) a held-out Inverse Cloze
probe over unseen articles and (2) the development questions, ranking the same
corpus chunks that `retrieval_dense` ranks. Progress goes to stderr and the JSON
report is written to a new output directory.

`--legislation DIR` adds in-force rows from the team's Hugging Face export
`sunnakh/uzbek-legislation` (the `articles` Parquet shards) to the training set.
Rows are deduplicated, and any row that shares a 10-token run with a probe or
evidence article, in either Uzbek script, is dropped so the evaluation stays unseen.

`--exclude-cases FILE` (repeatable) treats the evidence of further case files, such
as draft question sets, like benchmark evidence: out of training and out of the probe.
Their dev questions are ranked with the benchmark's; their test questions stay unused.
`--question-pairs FILE` adds supervised (question, provision) pairs, for example
generated everyday questions. Pairs that point at excluded or held-out articles are
dropped and counted.
"""

import argparse
import hashlib
import json
import math
import platform
import random
import re
import sys
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from importlib import import_module, metadata
from pathlib import Path, PurePath
from time import perf_counter
from typing import Any, Protocol

from experiments.retrieval_dense import DENSE_MODELS, passage_chunks, rank_passages
from huquqim_ml.common.text import search_copy
from huquqim_ml.evaluation.cases import EvalCase, evidence_groups, load_cases
from huquqim_ml.retrieval.bm25 import tokenize

DEPTH = 20
_SENTENCE_END = re.compile(r"(?<=[.;:])\s+")
_MIN_CHARS, _MAX_CHARS, _MIN_WORDS = 40, 400, 6

LEGISLATION_DATASET = "sunnakh/uzbek-legislation"
# Shard sizes match this Hub commit; the gated repository hides LFS hashes, so the
# report records local SHA-256 digests instead.
LEGISLATION_REVISION = "126a7bb1a12e597040238c7205b9c3d752b9e8aa"
LEGISLATION_SPLITS = ("uz_latn", "uz_cyrl", "ru", "en")
_LEGISLATION_COLUMNS = ["seq", "lex_uz_doc", "lang", "kind", "status", "text"]
_TRAIN_KINDS = frozenset({"base", "insert", "point"})
_SHINGLE_TOKENS = 10


def _log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def sentences(text: str) -> list[tuple[int, int]]:
    """Return candidate pseudo-query spans as half-open character offsets."""
    spans, start = [], 0
    for boundary in [*_SENTENCE_END.finditer(text), None]:
        end = boundary.start() if boundary else len(text)
        piece = text[start:end].strip()
        if _MIN_CHARS <= len(piece) <= _MAX_CHARS and len(piece.split()) >= _MIN_WORDS:
            left = start + text[start:end].index(piece)
            spans.append((left, left + len(piece)))
        start = boundary.end() if boundary else len(text)
    return spans


def ict_pair(text: str, rng: random.Random, keep_probability: float) -> tuple[str, str] | None:
    """Cut one sentence as the query; usually remove it from the positive passage."""
    spans = sentences(text)
    if len(spans) < 2:
        return None
    left, right = rng.choice(spans)
    query = text[left:right]
    passage = text if rng.random() < keep_probability else text[:left] + " " + text[right:]
    return query, search_copy(passage)


def case_evidence_ids(cases: Iterable[EvalCase]) -> set[str]:
    """Protect every alternative evidence provision, regardless of split."""
    return {pid for case in cases for group in evidence_groups(case) for pid in group}


def split_articles(
    rows: list[dict[str, Any]], excluded: set[str], holdout_fraction: float, seed: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    usable = [row for row in rows if row["provision_version_id"] not in excluded]
    usable = [row for row in usable if len(sentences(row["source_text"])) >= 2]
    order = sorted(usable, key=lambda row: row["provision_version_id"])
    random.Random(seed).shuffle(order)
    cut = max(1, round(len(order) * holdout_fraction))
    return order[cut:], order[:cut]


def batch_pairs(
    rows: list[dict[str, Any]], rng: random.Random, keep_probability: float
) -> list[tuple[str, str]]:
    """One training pair per distinct provision: a question pair or an ICT pair.

    Two rows of the same provision in one batch would each be the other's negative.
    """
    pairs, seen = [], set()
    for row in rows:
        provision = row["provision_version_id"]
        if provision in seen:
            continue
        if "query" in row:
            pair: tuple[str, str] | None = (row["query"], search_copy(row["source_text"]))
        else:
            pair = ict_pair(row["source_text"], rng, keep_probability)
        if pair:
            seen.add(provision)
            pairs.append(pair)
    return pairs


def question_rows(
    pairs: Iterable[Mapping[str, Any]],
    provisions: Mapping[str, str],
    blocked: set[str],
) -> tuple[list[dict[str, str]], dict[str, int]]:
    """Attach article text to (question, provision) pairs; drop blocked or unknown ones."""
    counts: Counter[str] = Counter()
    rows = []
    for pair in pairs:
        counts["pairs"] += 1
        provision = pair["provision_version_id"]
        if provision not in provisions:
            raise ValueError(f"question pair {pair['id']} cites an unknown provision {provision}")
        if provision in blocked:
            counts["dropped_evaluation_article"] += 1
            continue
        rows.append(
            {
                "provision_version_id": provision,
                "source_text": provisions[provision],
                "query": pair["question"],
            }
        )
    counts["kept"] = len(rows)
    return rows, dict(counts)


def _json_default(value: object) -> str:
    """Let the JSON encoder stringify paths wherever they occur in the report."""
    if isinstance(value, PurePath):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def shingles(text: str) -> set[int]:
    """Hash every run of 10 tokens, with Uzbek Cyrillic converted to Latin."""
    tokens = tokenize(text, transliterate=True)
    return {
        hash(tuple(tokens[index : index + _SHINGLE_TOKENS]))
        for index in range(len(tokens) - _SHINGLE_TOKENS + 1)
    }


def _fingerprint(text: str) -> bytes:
    return hashlib.blake2b(search_copy(text).encode(), digest_size=16).digest()


def legislation_rows(
    rows: Iterable[Mapping[str, Any]],
    protected: Iterable[str],
    known: Iterable[str],
    limit: int,
    seed: int,
) -> tuple[list[dict[str, str]], dict[str, int]]:
    """Sample up to ``limit`` in-force, unseen, distinct Hub rows that yield an ICT pair.

    ``protected`` holds probe and evidence texts; ``known`` holds texts already in
    the training set. Counts explain every dropped row. Memory stays bounded: texts
    are deduplicated by 16-byte fingerprints and only the sample is kept (reservoir).
    """
    guard: set[int] = set()
    for text in protected:
        guard |= shingles(text)
    seen = {_fingerprint(text) for text in known}
    rng = random.Random(seed)
    counts: Counter[str] = Counter()
    kept: list[dict[str, str]] = []
    for row in rows:
        counts["rows"] += 1
        text = row["text"] or ""
        if row["status"] != "Y" or row["kind"] not in _TRAIN_KINDS:
            counts["not_in_force_or_not_provision"] += 1
        elif len(sentences(text)) < 2:
            counts["fewer_than_two_sentences"] += 1
        elif (key := _fingerprint(text)) in seen:
            counts["duplicate_text"] += 1
        elif not guard.isdisjoint(shingles(text)):
            seen.add(key)
            counts["overlaps_probe_or_evidence"] += 1
        else:
            seen.add(key)
            counts["kept"] += 1
            item = {
                "provision_version_id": f"hub:{row['lang']}:{row['lex_uz_doc']}:{row['seq']}",
                "source_text": text,
            }
            if len(kept) < limit:
                kept.append(item)
            elif (slot := rng.randrange(counts["kept"])) < limit:
                kept[slot] = item
    return kept, {**counts, "kept": counts["kept"]}


def legislation_shards(directory: Path, splits: list[str]) -> list[Path]:
    files = sorted(path for split in splits for path in directory.glob(f"{split}-*.parquet"))
    if not files:
        raise FileNotFoundError(f"no {'/'.join(splits)} Parquet shards in {directory}")
    return files


def _read_shards(files: list[Path]) -> Iterator[dict[str, Any]]:
    parquet = import_module("pyarrow.parquet")
    for path in files:
        _log(f"reading {path.name}")
        shard = parquet.ParquetFile(path)
        for batch in shard.iter_batches(batch_size=4096, columns=_LEGISLATION_COLUMNS):
            yield from batch.to_pylist()


class _Encoder:
    """Chunk and encode the search corpus exactly as `retrieval_dense` does."""

    def __init__(self, model: Any, spec: Any, batch_size: int) -> None:
        self.model, self.spec, self.batch_size = model, spec, batch_size

    def corpus(self, texts: list[tuple[str, str]]) -> tuple[list[str], Any]:
        ids, passages = [], []
        self.model.max_seq_length = min(self.spec.max_sequence_length, 512)
        for provision, text in texts:
            offsets = self.model.tokenizer(
                text, add_special_tokens=False, truncation=False, return_offsets_mapping=True
            )["offset_mapping"]
            for chunk in passage_chunks(text, offsets):
                ids.append(provision)
                passages.append(self.spec.passage_prefix + chunk)
        vectors = self.model.encode(
            passages,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_tensor=True,
            show_progress_bar=False,
            prompt="",
        )
        return ids, vectors

    def queries(self, questions: list[str]) -> Any:
        if self.spec.query_prompt_name:
            return self.model.encode(
                questions,
                batch_size=self.batch_size,
                normalize_embeddings=True,
                convert_to_tensor=True,
                show_progress_bar=False,
                prompt_name=self.spec.query_prompt_name,
            )
        return self.model.encode(
            [self.spec.query_prefix + question for question in questions],
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_tensor=True,
            show_progress_bar=False,
            prompt="",
        )

    def rankings(self, ids: list[str], corpus: Any, questions: list[str]) -> list[list[str]]:
        if not questions:
            return []
        scores = (self.queries(questions) @ corpus.T).float().cpu().tolist()
        return [rank_passages(ids, row, DEPTH) for row in scores]


def _first_rank(ranked: list[str], group: list[str]) -> int | None:
    return next((rank for rank, pid in enumerate(ranked, 1) if pid in group), None)


class RankingEncoder(Protocol):
    def corpus(self, texts: list[tuple[str, str]]) -> tuple[list[str], Any]: ...

    def rankings(self, ids: list[str], corpus: Any, questions: list[str]) -> list[list[str]]: ...


def evaluate(
    encoder: RankingEncoder,
    search_rows: list[tuple[str, str]],
    probe: list[tuple[str, str, str]],
    cases: list[EvalCase],
) -> dict[str, Any]:
    """Score the held-out probe and the development questions."""
    # Probe index: unseen articles lose their pseudo-query sentence, the rest stay intact.
    removed = {provision: passage for provision, _, passage in probe}
    probe_ids, probe_corpus = encoder.corpus(
        [(pid, removed.get(pid, text)) for pid, text in search_rows]
    )
    probe_ranked = encoder.rankings(probe_ids, probe_corpus, [query for _, query, _ in probe])
    ranks = [
        _first_rank(ranked, [pid]) for (pid, _, _), ranked in zip(probe, probe_ranked, strict=True)
    ]
    found = [rank for rank in ranks if rank is not None]

    def recall(k: int) -> float:
        return round(sum(1 for rank in found if rank <= k) / len(probe), 4) if probe else math.nan

    ids, corpus = encoder.corpus(search_rows)
    dev_ranked = encoder.rankings(ids, corpus, [case["question"] for case in cases])
    dev: list[dict[str, Any]] = [
        {
            "id": case["id"],
            "input_locale": case["benchmark"]["input_locale"],
            "evidence_group_ranks": [_first_rank(ranked, group) for group in evidence_groups(case)],
        }
        for case, ranked in zip(cases, dev_ranked, strict=True)
    ]
    by_journey: dict[str, list[dict[str, Any]]] = {}
    for case, result in zip(cases, dev, strict=True):
        by_journey.setdefault(case["benchmark"]["journey"], []).append(result)
    return {
        "probe": {
            "queries": len(probe),
            "recall@1": recall(1),
            "recall@5": recall(5),
            "recall@20": recall(20),
            "mrr@20": round(sum(1 / rank for rank in found) / len(probe), 4) if probe else None,
        },
        "dev_summary": dev_summary(dev),
        "dev_summary_by_journey": {
            journey: dev_summary(results) for journey, results in by_journey.items()
        },
        "dev_cases": dev,
    }


def dev_summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Count answerable dev questions whose every evidence group is in the top 1, 5 and 20."""
    answerable = [result["evidence_group_ranks"] for result in results]
    answerable = [ranks for ranks in answerable if ranks]

    def covered(k: int) -> int:
        return sum(all(rank is not None and rank <= k for rank in ranks) for ranks in answerable)

    return {
        "answerable": len(answerable),
        "all_evidence_top1": covered(1),
        "all_evidence_top5": covered(5),
        "all_evidence_top20": covered(20),
    }


def train(
    model: Any,
    torch: Any,
    rows: list[dict[str, Any]],
    args: argparse.Namespace,
    spec: Any,
) -> list[float]:
    """Contrastive training with in-batch negatives (multiple negatives ranking loss)."""
    functional = import_module("torch.nn.functional")
    backbone = model[0].auto_model
    # Freezing the 250k-token embedding matrix halves the optimizer memory on a 12 GB card.
    backbone.get_input_embeddings().weight.requires_grad_(False)
    backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate, weight_decay=0.01)
    steps_per_epoch = len(rows) // args.batch_size
    total = max(1, steps_per_epoch * args.epochs)
    warmup = max(1, round(total * 0.1))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: (
            min(1.0, (step + 1) / warmup) * max(0.0, (total - step) / (total - warmup + 1))
        ),
    )
    rng = random.Random(args.seed)
    device = model.device
    losses = []

    def embed(texts: list[str], length: int) -> Any:
        model.max_seq_length = length
        features = {key: value.to(device) for key, value in model.tokenize(texts).items()}
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            output = model(features)["sentence_embedding"]
        return functional.normalize(output.float(), dim=-1)

    model.train()
    step = 0
    for epoch in range(args.epochs):
        order = rows[:]
        rng.shuffle(order)
        epoch_loss, batches = 0.0, 0
        for start in range(0, steps_per_epoch * args.batch_size, args.batch_size):
            pairs = batch_pairs(order[start : start + args.batch_size], rng, args.keep_probability)
            if len(pairs) < 2:
                continue
            queries = [spec.query_prefix + query for query, _ in pairs]
            if spec.query_prompt_name:
                queries = [model.prompts[spec.query_prompt_name] + query for query, _ in pairs]
            passages = [spec.passage_prefix + passage for _, passage in pairs]
            query_vectors = embed(queries, args.query_tokens)
            passage_vectors = embed(passages, args.passage_tokens)
            scores = query_vectors @ passage_vectors.T * args.scale
            labels = torch.arange(len(pairs), device=device)
            loss = functional.cross_entropy(scores, labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            scheduler.step()
            step += 1
            epoch_loss += float(loss.detach())
            batches += 1
            if step % 20 == 0:
                _log(f"epoch {epoch + 1} step {step}/{total} loss {epoch_loss / batches:.4f}")
        losses.append(round(epoch_loss / max(1, batches), 4))
        _log(f"epoch {epoch + 1} mean loss {losses[-1]}")
    model.eval()
    return losses


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("corpus", type=Path, help="prepared corpus directory")
    parser.add_argument("benchmark", type=Path, help="directory with cases.jsonl")
    parser.add_argument("output", type=Path, help="new directory for report.json")
    parser.add_argument("--model", choices=tuple(DENSE_MODELS), default="BAAI/bge-m3")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--scale", type=float, default=20.0)
    parser.add_argument("--query-tokens", type=int, default=64)
    parser.add_argument("--passage-tokens", type=int, default=256)
    parser.add_argument("--keep-probability", type=float, default=0.1)
    parser.add_argument("--holdout-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument(
        "--exclude-cases",
        type=Path,
        action="append",
        default=[],
        help="case file whose evidence stays out of training and the probe (repeatable)",
    )
    parser.add_argument(
        "--question-pairs", type=Path, help="JSONL of {id, question, provision_version_id}"
    )
    parser.add_argument(
        "--question-repeat", type=int, default=1, help="times each question pair is used per epoch"
    )
    parser.add_argument(
        "--legislation", type=Path, help="directory with sunnakh/uzbek-legislation article shards"
    )
    parser.add_argument(
        "--legislation-splits",
        default="uz_latn",
        help=f"comma-separated subset of {','.join(LEGISLATION_SPLITS)}",
    )
    parser.add_argument(
        "--legislation-limit", type=int, default=20000, help="sampled Hub rows to add"
    )
    parser.add_argument("--save-model", action="store_true", help="also save the adapted model")
    parser.add_argument("--dry-run", action="store_true", help="prepare data only, no torch")
    args = parser.parse_args()

    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    if not args.output.parent.is_dir():
        parser.error(f"output parent is missing: {args.output.parent}")
    splits = [split.strip() for split in args.legislation_splits.split(",") if split.strip()]
    if unknown := sorted(set(splits) - set(LEGISLATION_SPLITS)):
        parser.error(f"unknown legislation splits: {', '.join(unknown)}")
    if args.legislation_limit < 1:
        parser.error("legislation limit must be positive")
    if args.question_repeat < 1:
        parser.error("question repeat must be positive")

    started = perf_counter()
    provisions = [
        json.loads(line) for line in (args.corpus / "provisions.jsonl").read_bytes().splitlines()
    ]
    search_rows = [
        (row["provision_version_id"], row["search_text"])
        for row in map(json.loads, (args.corpus / "search.jsonl").read_bytes().splitlines())
    ]
    cases_path = args.benchmark / "cases.jsonl"
    cases, cases_sha256 = load_cases(cases_path)
    excluded = case_evidence_ids(cases)
    dev_cases = [case for case in cases if case.get("benchmark", {}).get("split") == "dev"]
    train_rows, holdout_rows = split_articles(
        provisions, excluded, args.holdout_fraction, args.seed
    )
    probe_rng = random.Random(args.seed + 1)
    probe = []
    for row in holdout_rows:
        spans = sentences(row["source_text"])
        left, right = probe_rng.choice(spans)
        text = row["source_text"]
        probe.append(
            (
                row["provision_version_id"],
                text[left:right],
                search_copy(text[:left] + " " + text[right:]),
            )
        )
    # Further case files are removed after the split and the probe draw, so the
    # remaining probe queries stay identical to runs without them.
    exclude_files = []
    for path in args.exclude_cases:
        extra_cases, extra_sha256 = load_cases(path)
        # Their articles never reach training, so their dev split is a fair extra check.
        dev_cases += [
            case for case in extra_cases if case.get("benchmark", {}).get("split") == "dev"
        ]
        known = len(excluded)
        excluded |= case_evidence_ids(extra_cases)
        exclude_files.append(
            {
                "file": path.name,
                "sha256": extra_sha256,
                "cases": len(extra_cases),
                "new_articles": len(excluded) - known,
            }
        )
    train_rows = [row for row in train_rows if row["provision_version_id"] not in excluded]
    holdout_rows = [row for row in holdout_rows if row["provision_version_id"] not in excluded]
    probe = [item for item in probe if item[0] not in excluded]
    data: dict[str, Any] = {
        "articles": len(provisions),
        "excluded_evidence_articles": sorted(excluded),
        "train_articles": len(train_rows),
        "holdout_articles": len(holdout_rows),
        "dev_questions": len(dev_cases),
    }
    shards: list[dict[str, Any]] = []
    if args.legislation is not None:
        files = legislation_shards(args.legislation, splits)
        shards = [
            {"file": path.name, "bytes": path.stat().st_size, "sha256": _sha256(path)}
            for path in files
        ]
        protected = [
            row["source_text"] for row in provisions if row["provision_version_id"] in excluded
        ]
        protected += [row["source_text"] for row in holdout_rows]
        sample, counts = legislation_rows(
            _read_shards(files),
            protected,
            (row["source_text"] for row in train_rows),
            args.legislation_limit,
            args.seed + 2,
        )
        train_rows = train_rows + sample
        data["legislation"] = {
            "dataset": LEGISLATION_DATASET,
            "revision": LEGISLATION_REVISION,
            "splits": splits,
            "filter_counts": counts,
            "sampled_rows": len(sample),
        }
        data["train_articles"] = len(train_rows)
    data["exclude_cases"] = exclude_files
    questions_sha256 = None
    if args.question_pairs is not None:
        texts = {row["provision_version_id"]: row["source_text"] for row in provisions}
        blocked = excluded | {row["provision_version_id"] for row in holdout_rows}
        raw = args.question_pairs.read_bytes()
        questions_sha256 = hashlib.sha256(raw).hexdigest()
        extra_questions, question_counts = question_rows(
            map(json.loads, raw.splitlines()), texts, blocked
        )
        train_rows = train_rows + extra_questions * args.question_repeat
        data["question_pairs"] = question_counts
        data["train_rows"] = len(train_rows)
    _log(json.dumps(data, ensure_ascii=False))
    if args.dry_run:
        print(
            json.dumps(
                {"dry_run": True, "data": data, "sample_query": probe[0][1]},
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    torch = import_module("torch")
    torch.manual_seed(args.seed)
    spec = DENSE_MODELS[args.model]
    package = import_module("sentence_transformers")
    _log(f"loading {args.model}@{spec.revision[:7]} on {args.device}")
    model = package.SentenceTransformer(
        args.model,
        revision=spec.revision,
        device=args.device,
        trust_remote_code=False,
        model_kwargs={"use_safetensors": spec.safetensors},
    )
    encoder = _Encoder(model, spec, batch_size=16)
    _log("evaluating base model")
    before = evaluate(encoder, search_rows, probe, dev_cases)
    _log(json.dumps(before["probe"]))
    _log(f"training on {len(train_rows)} articles")
    train_started = perf_counter()
    losses = train(model, torch, train_rows, args, spec)
    train_seconds = perf_counter() - train_started
    _log("evaluating adapted model")
    after = evaluate(encoder, search_rows, probe, dev_cases)
    _log(json.dumps(after["probe"]))

    report = {
        "method": "inverse_cloze_task_in_batch_negatives",
        "warning": (
            "label-free domain adaptation; dev questions are unreviewed, only 3 answerable"
        ),
        "model": args.model,
        "revision": spec.revision,
        "config": vars(args),
        "data": data,
        "inputs": {
            "corpus_manifest_sha256": _sha256(args.corpus / "manifest.json"),
            "search_sha256": _sha256(args.corpus / "search.jsonl"),
            "provisions_sha256": _sha256(args.corpus / "provisions.jsonl"),
            "cases_sha256": cases_sha256,
            "question_pairs_sha256": questions_sha256,
            "legislation_shards": shards,
            "script_sha256": _sha256(Path(__file__)),
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name() if args.device.startswith("cuda") else None,
            "peak_gpu_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2)
            if args.device.startswith("cuda")
            else None,
            "packages": {
                name: metadata.version(name) for name in ("sentence-transformers", "transformers")
            },
        },
        "train_loss_by_epoch": losses,
        "train_seconds": round(train_seconds, 1),
        "total_seconds": round(perf_counter() - started, 1),
        "before": before,
        "after": after,
    }
    args.output.mkdir()
    (args.output / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=_json_default) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    if args.save_model:
        model.save(str(args.output / "model"))
    _log(f"saved {args.output / 'report.json'}")
    print(json.dumps({"before": before, "after": after}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
