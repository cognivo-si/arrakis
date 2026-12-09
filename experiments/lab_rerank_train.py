"""Lab: fine-tune bge-reranker-v2-m3 on synthetic LexUZ queries, then compare base vs fine-tuned.

Training data: for each corpus article (never one of the 39 evaluation answers), one of its own
sentences becomes the query; the rest of the article is the positive; two other articles of the
same act and one random article are the negatives (inverse cloze task). No human labels.
Evaluation: the 39 development questions, hybrid search + reranker over the top 30.
KEEP the fine-tuned reranker only if top-1 improves and neither top-5 nor top-20 drops.
"""

import argparse
import hashlib
import json
import random
import re
import time
from collections import defaultdict
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def load_provisions(corpus: Path) -> list[dict]:
    with (corpus / "provisions.jsonl").open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def gold_ids(cases: Path) -> set[str]:
    ids: set[str] = set()
    with cases.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                for group in json.loads(line).get("evidence_groups", []):
                    ids.update(group)
    return ids


def sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.;:])\s+|\n+", text)
    return [p.strip() for p in parts if 40 <= len(p.strip()) <= 250]


def build_groups(provisions: list[dict], exclude: set[str], count: int, seed: int) -> list[tuple]:
    rng = random.Random(seed)
    usable = [
        p
        for p in provisions
        if len(p["source_text"]) >= 200 and p["provision_version_id"] not in exclude
    ]
    by_act: dict[str, list[dict]] = defaultdict(list)
    for p in usable:
        by_act[p["official_act_id"]].append(p)
    rng.shuffle(usable)
    groups = []
    for p in usable:
        if len(groups) >= count:
            break
        options = sentences(p["source_text"])
        same_act = [q for q in by_act[p["official_act_id"]] if q is not p]
        if not options or len(same_act) < 2:
            continue
        query = rng.choice(options)
        positive = p["source_text"].replace(query, " ").strip()
        if len(positive) < 100:
            positive = p["source_text"]
        negatives = [q["source_text"] for q in rng.sample(same_act, 2)]
        other = rng.choice(usable)
        while other["official_act_id"] == p["official_act_id"]:
            other = rng.choice(usable)
        negatives.append(other["source_text"])
        groups.append((query, positive[:1500], [n[:1500] for n in negatives]))
    return groups


def save(model, tokenizer, out: Path) -> None:
    model.save_pretrained(out, safe_serialization=True)
    tokenizer.save_pretrained(out)


def train(args: argparse.Namespace, groups: list[tuple]) -> Path:
    device = torch.device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(args.base, local_files_only=True).to(
        device
    )
    # The 250k-token embedding table is half the model; freezing it keeps optimizer memory in 12 GB.
    for parameter in model.base_model.embeddings.parameters():
        parameter.requires_grad = False
    # Non-reentrant checkpointing: with frozen embeddings the reentrant kind passes no gradient
    # into the encoder layers, so only the classifier head would learn.
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    steps = len(groups) // args.batch
    if args.max_steps:
        steps = min(steps, args.max_steps)
    warmup = max(1, steps // 20)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1.0, (s + 1) / warmup) * max(0.0, 1 - s / max(1, steps))
    )
    use_bf16 = device.type == "cuda"
    per_pass = max(1, steps // max(1, args.epochs))
    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    print(
        f"trainable parameters: {sum(p.numel() for p in trainable):,} (frozen {frozen:,})",
        flush=True,
    )
    start = time.time()
    for step in range(steps):
        batch = groups[step * args.batch : (step + 1) * args.batch]
        queries, texts = [], []
        for query, positive, negatives in batch:
            for text in [positive, *negatives]:
                queries.append(query)
                texts.append(text)
        encoded = tokenizer(
            queries,
            texts,
            truncation="only_second",
            max_length=args.max_length,
            padding=True,
            return_tensors="pt",
        ).to(device)
        try:
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(**encoded).logits.view(len(batch), -1).float()
            # Listwise loss: the positive (column 0) must outscore its negatives.
            loss = torch.nn.functional.cross_entropy(
                logits, torch.zeros(len(batch), dtype=torch.long, device=device)
            )
            loss.backward()
        except torch.OutOfMemoryError:
            raise SystemExit(
                "GPU out of memory: rerun the same command with --batch 2 --max-length 384"
            ) from None
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        if step == 0 or (step + 1) % 25 == 0 or step + 1 == steps:
            per_step = (time.time() - start) / (step + 1)
            print(
                f"step {step + 1}/{steps} loss {loss.item():.4f} {per_step:.2f}s/step "
                f"eta {per_step * (steps - step - 1) / 60:.1f} min",
                flush=True,
            )
        if (step + 1) % per_pass == 0 and step + 1 < steps:
            save(model, tokenizer, args.out / "rerank-ft")
            print(f"pass {(step + 1) // per_pass} saved", flush=True)
            model.train()
    out = args.out / "rerank-ft"
    save(model, tokenizer, out)
    sha = hashlib.sha256((out / "model.safetensors").read_bytes()).hexdigest()
    (out / "model.safetensors.sha256").write_text(f"{sha}  model.safetensors\n", encoding="utf-8")
    print(f"saved {out}  sha256 {sha}", flush=True)
    return out


def evaluate_setup(args: argparse.Namespace, name: str, reranker_dir: Path | None) -> dict:
    from huquqim_ml.evaluation import evaluate, load_cases
    from huquqim_ml.retrieval import rerank as rerank_module

    cases, _ = load_cases(args.cases)
    if args.max_cases:
        cases = cases[: args.max_cases]
    reranker = None
    if reranker_dir is not None:
        weights = (reranker_dir / "model.safetensors").read_bytes()
        # The serving loader pins the base weights; allow this run's own file for the comparison.
        rerank_module.RERANK_WEIGHTS_SHA256 = hashlib.sha256(weights).hexdigest()
        reranker = rerank_module.CrossEncoderReranker(reranker_dir, args.device)
    run = evaluate(
        args.corpus,
        cases,
        top_k=20,
        journey_scope="predicted",
        retriever="hybrid",
        vectors=args.vectors,
        model_dir=args.bge,
        dense_device=args.device,
        reranker=reranker,
        rerank_depth=30,
        oracle_locale=False,
        query_expansion=False,
    )
    rows = [r for r in run.results if r.evidence_groups or r.required_provisions]
    result = {
        "setup": name,
        "cases": len(rows),
        **{f"top_{k}": sum(r.covered_at[k] for r in rows) for k in (1, 5, 20)},
    }
    print(json.dumps(result), flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--vectors", type=Path, required=True)
    parser.add_argument("--bge", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True, help="base reranker directory")
    parser.add_argument("--cases", type=Path, required=True, help="general-domains-v1.jsonl")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--groups", type=int, default=0, help="cap on examples per pass (0 = all)")
    parser.add_argument(
        "--epochs", type=int, default=1, help="passes, each with new query sentences"
    )
    parser.add_argument("--batch", type=int, default=4, help="groups per step (4 texts each)")
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument(
        "--max-cases", type=int, default=0, help="evaluate only the first N (smoke)"
    )
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument(
        "--skip-train", action="store_true", help="evaluate an existing OUT/rerank-ft"
    )
    parser.add_argument("--skip-eval", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    tuned = args.out / "rerank-ft"
    if not args.skip_train:
        exclude = gold_ids(args.cases)
        provisions = load_provisions(args.corpus)
        groups = []
        for epoch in range(args.epochs):
            groups += build_groups(provisions, exclude, args.groups or 10**9, args.seed + epoch)
        print(
            f"training groups: {len(groups)} (excluded {len(exclude)} evaluation answers)",
            flush=True,
        )
        tuned = train(args, groups)
        if args.device == "cuda":
            torch.cuda.empty_cache()
    if args.skip_eval:
        return
    results = [
        evaluate_setup(args, "hybrid+base-reranker", args.base),
        evaluate_setup(args, "hybrid+finetuned-reranker", tuned),
    ]
    base, ft = results
    keep = (
        ft["top_1"] > base["top_1"]
        and ft["top_5"] >= base["top_5"]
        and ft["top_20"] >= base["top_20"]
    )
    verdict = "KEEP" if keep else "DROP"
    print(f"\nbase  top1/5/20 = {base['top_1']}/{base['top_5']}/{base['top_20']}")
    print(f"tuned top1/5/20 = {ft['top_1']}/{ft['top_5']}/{ft['top_20']}")
    print(f"DECISION: {verdict}")
    (args.out / "rerank-comparison.json").write_text(
        json.dumps(
            {
                "results": results,
                "decision": verdict,
                "args": {k: str(v) for k, v in vars(args).items()},
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
