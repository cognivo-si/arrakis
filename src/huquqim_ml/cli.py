"""Command line: capture, rebuild, verify and search prepared corpora.

python -m huquqim_ml.cli prepare --source PARQUET_ROOT --raw-html PAGE OUTPUT
python -m huquqim_ml.cli rebuild CORPUS OUTPUT
python -m huquqim_ml.cli verify CORPUS
python -m huquqim_ml.cli search CORPUS QUESTION [--top-k N]
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from huquqim_ml.corpus import capture_snapshot, prepare_corpus, read_snapshot, verify_corpus
from huquqim_ml.retrieval import DEFAULT_TOP_K, Bm25Index


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="huquqim_ml.cli", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    prepare = commands.add_parser("prepare", help="capture the wage slice and build a corpus")
    prepare.add_argument("--source", type=Path, required=True, help="root of the Parquet export")
    prepare.add_argument(
        "--raw-html", type=Path, required=True, help="downloaded lex.uz page of the document"
    )
    prepare.add_argument("output", type=Path, help="new corpus directory")

    rebuild = commands.add_parser("rebuild", help="rebuild a corpus from its own snapshot")
    rebuild.add_argument("corpus", type=Path)
    rebuild.add_argument("output", type=Path, help="new corpus directory")

    verify = commands.add_parser("verify", help="check a corpus against its manifest")
    verify.add_argument("corpus", type=Path)

    search = commands.add_parser("search", help="rank a corpus's provisions with BM25")
    search.add_argument("corpus", type=Path)
    search.add_argument("question")
    search.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)

    args = parser.parse_args(argv)
    result: Any
    try:
        if args.command == "prepare":
            snapshot = capture_snapshot(args.source, args.raw_html)
            result = prepare_corpus(snapshot, args.output)
        elif args.command == "rebuild":
            result = prepare_corpus(read_snapshot(args.corpus), args.output)
        elif args.command == "verify":
            result = verify_corpus(args.corpus)
        else:
            index = Bm25Index.from_corpus(args.corpus)
            result = {
                "corpus_manifest_sha256": index.corpus_manifest_sha256,
                "hits": [asdict(hit) for hit in index.search(args.question, args.top_k)],
            }
    except (OSError, ValueError) as error:
        parser.exit(1, f"error: {error}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
