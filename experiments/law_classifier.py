"""Our own law classifier: which of the 29 laws does a question belong to?

Built and trained from scratch by the team (no pretrained weights). Features are hashed words
and character n-grams (so "oyligimni" and "oylik" share pieces), averaged by an embedding bag,
then one optional hidden layer and a softmax over the laws.

Training data: short random snippets of every article, labeled with the article's law
(official_act_id). The articles that answer the 39 test questions are left out of training.
Test: the 39 development questions, labeled with the law of their gold article.

Compares: majority-class baseline, BM25 keyword baseline, and three settings of our network.
"""

import argparse
import json
import random
import time
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import torch
from torch import nn

from huquqim_ml.retrieval.bm25 import Bm25Index, tokenize

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT.parent / "huquqim-ai-data"
CORPUS = "lexuz/broad/sha256-16157a8bc6678d4af55354bb409efae438af0bda96a2f580ed4aed1f2325885b"
CASES = "evaluation/general-domains-v1.jsonl"
BUCKETS = 2**18
SETTINGS = {
    "words": {"char_ngrams": False, "hidden": 0},
    "words+chars": {"char_ngrams": True, "hidden": 0},
    "words+chars+hidden": {"char_ngrams": True, "hidden": 256},
}


def features(text: str, char_ngrams: bool) -> list[int]:
    """Hash words (and their 3-5 character pieces) into fixed buckets; Cyrillic → Latin first."""
    words = tokenize(text, transliterate=True)
    keys = [f"w:{w}" for w in words]
    if char_ngrams:
        for word in words:
            padded = f"<{word}>"
            for n in (3, 4, 5):
                keys += [f"c:{padded[i : i + n]}" for i in range(len(padded) - n + 1)]
    return [zlib.crc32(key.encode()) % BUCKETS for key in keys] or [0]


class LawClassifier(nn.Module):
    def __init__(self, classes: int, dim: int, hidden: int) -> None:
        super().__init__()
        self.bag = nn.EmbeddingBag(BUCKETS, dim, mode="mean")
        layers: list[nn.Module] = []
        if hidden:
            layers += [nn.Linear(dim, hidden), nn.ReLU(), nn.Dropout(0.3)]
        layers.append(nn.Linear(hidden or dim, classes))
        self.head = nn.Sequential(*layers)

    def forward(self, ids: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
        return self.head(self.bag(ids, offsets))


def pack(rows: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
    offsets = torch.tensor([0] + [len(r) for r in rows[:-1]]).cumsum(0)
    return torch.tensor([i for r in rows for i in r]), offsets


def snippets(text: str, count: int, rng: random.Random) -> list[str]:
    """Short windows of an article, so training text looks more like a short question."""
    words = text.split()
    out = []
    for _ in range(count):
        size = rng.randint(6, 30)
        start = rng.randint(0, max(0, len(words) - size))
        out.append(" ".join(words[start : start + size]))
    return out


def train_model(
    name: str,
    train: list[tuple[str, int]],
    valid: list[tuple[str, int]],
    classes: int,
    args: argparse.Namespace,
) -> tuple[LawClassifier, float]:
    setting = SETTINGS[name]
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    model = LawClassifier(classes, args.dim, setting["hidden"])
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()
    encoded = [(features(t, setting["char_ngrams"]), y) for t, y in train]
    valid_x = [features(t, setting["char_ngrams"]) for t, _ in valid]
    valid_y = torch.tensor([y for _, y in valid])
    started = time.time()
    for epoch in range(args.epochs):
        model.train()
        rng.shuffle(encoded)
        total = 0.0
        for start in range(0, len(encoded), args.batch):
            batch = encoded[start : start + args.batch]
            ids, offsets = pack([x for x, _ in batch])
            loss = loss_fn(model(ids, offsets), torch.tensor([y for _, y in batch]))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
        accuracy = (predict(model, valid_x).argmax(1) == valid_y).float().mean().item()
        print(
            f"  [{name}] epoch {epoch + 1}/{args.epochs} loss {total / len(encoded):.3f} "
            f"held-out accuracy {accuracy:.3f} ({time.time() - started:.0f}s)",
            flush=True,
        )
    return model, accuracy


@torch.no_grad()
def predict(model: LawClassifier, rows: list[list[int]]) -> torch.Tensor:
    model.eval()
    return model(*pack(rows))


def score(ranked: list[list[int]], gold: list[int], locales: list[str]) -> dict:
    by_locale: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    top1 = top3 = 0
    for order, answer, locale in zip(ranked, gold, locales, strict=True):
        hit = answer == order[0]
        top1 += hit
        top3 += answer in order[:3]
        by_locale[locale][0] += hit
        by_locale[locale][1] += 1
    return {
        "top1": top1,
        "top3": top3,
        "top1_by_locale": {k: f"{v[0]}/{v[1]}" for k, v in sorted(by_locale.items())},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--out", type=Path, required=True, help="new folder for the saved model")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--snippets", type=int, default=6, help="training snippets per article")
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    data = args.data_root.resolve()
    corpus = data / CORPUS

    articles = [json.loads(line) for line in (corpus / "provisions.jsonl").open(encoding="utf-8")]
    cases = [json.loads(line) for line in (data / CASES).open(encoding="utf-8")]
    laws = sorted({a["official_act_id"] for a in articles})
    index = {law: i for i, law in enumerate(laws)}
    titles = {a["official_act_id"]: a["act_title"] for a in articles}
    gold_articles = {pid for c in cases for group in c["evidence_groups"] for pid in group}
    gold = [index[c["evidence_groups"][0][0].split(":")[1]] for c in cases]
    questions = [c["question"] for c in cases]
    locales = [c["locale"] for c in cases]

    # 1. Data preparation: drop the 39 answer articles, split the rest 90/10 by article.
    usable = [a for a in articles if a["provision_version_id"] not in gold_articles]
    rng = random.Random(args.seed)
    rng.shuffle(usable)
    cut = len(usable) // 10
    held_out, training = usable[:cut], usable[cut:]

    def examples(rows: list[dict], count: int) -> list[tuple[str, int]]:
        return [
            (f"{a['article_locator']} {text}", index[a["official_act_id"]])
            for a in rows
            for text in snippets(a["source_text"], count, rng)
        ]

    train = examples(training, args.snippets)
    valid = examples(held_out, 2)
    print(
        f"{len(laws)} laws · {len(articles)} articles · "
        f"{len(gold_articles)} test answers removed · {len(train)} training snippets · "
        f"{len(valid)} held-out snippets · 39 test questions",
        flush=True,
    )

    rows = {}
    # 2. Baseline: always guess the law with the most articles.
    majority = Counter(index[a["official_act_id"]] for a in training).most_common()
    rows["majority class"] = score([[m for m, _ in majority]] * 39, gold, locales)

    # 3. Baseline: keyword search, take the laws of the best-matching articles.
    bm25 = Bm25Index.from_corpus(corpus)
    keyword = []
    for question in questions:
        hits = [index[h.provision_version_id.split(":")[1]] for h in bm25.search(question, 50)]
        keyword.append(list(dict.fromkeys(hits)) or [majority[0][0]])
    rows["BM25 keyword search"] = score(keyword, gold, locales)

    # 4. Our network, three settings; select by held-out accuracy (not by the test questions).
    best_name, best_model, best_valid = None, None, -1.0
    for name in SETTINGS:
        model, valid_accuracy = train_model(name, train, valid, len(laws), args)
        logits = predict(model, [features(q, SETTINGS[name]["char_ngrams"]) for q in questions])
        ranked = logits.argsort(1, descending=True).tolist()
        rows[f"our network: {name}"] = score(ranked, gold, locales) | {
            "held_out_accuracy": round(valid_accuracy, 3)
        }
        if valid_accuracy > best_valid:
            best_name, best_model, best_valid = name, model, valid_accuracy

    # 5. Save the selected model so it can be loaded later without retraining.
    torch.save(best_model.state_dict(), args.out / "model.pt")
    (args.out / "config.json").write_text(
        json.dumps(
            {
                "setting": best_name,
                **SETTINGS[best_name],
                "dim": args.dim,
                "buckets": BUCKETS,
                "laws": laws,
                "titles": titles,
                "args": {k: str(v) for k, v in vars(args).items()},
                "results": rows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    best_logits = predict(
        best_model, [features(q, SETTINGS[best_name]["char_ngrams"]) for q in questions]
    )
    with (args.out / "predictions.jsonl").open("w", encoding="utf-8") as handle:
        for case, row, answer in zip(cases, best_logits.argmax(1).tolist(), gold, strict=True):
            handle.write(
                json.dumps(
                    {
                        "id": case["id"],
                        "locale": case["locale"],
                        "question": case["question"],
                        "gold": titles[laws[answer]],
                        "predicted": titles[laws[row]],
                        "correct": row == answer,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    print(f"\n{'approach':36} top-1  top-3  held-out  top-1 by language (of 39)")
    for name, row in rows.items():
        held = row.get("held_out_accuracy", "")
        print(f"{name:36} {row['top1']:5}  {row['top3']:5}  {held!s:8}  {row['top1_by_locale']}")
    print(f"\nselected (best held-out accuracy): our network: {best_name}")
    print(f"saved model, config and per-question predictions to {args.out}")


if __name__ == "__main__":
    main()
