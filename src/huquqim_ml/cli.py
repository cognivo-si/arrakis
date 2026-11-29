"""Command line: capture, rebuild and verify prepared corpora.

python -m huquqim_ml.cli prepare --source PARQUET_ROOT --raw-html PAGE OUTPUT
python -m huquqim_ml.cli rebuild CORPUS OUTPUT
python -m huquqim_ml.cli verify CORPUS
"""

import argparse
import json
from pathlib import Path

from huquqim_ml.corpus import capture_snapshot, prepare_corpus, read_snapshot, verify_corpus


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

    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            snapshot = capture_snapshot(args.source, args.raw_html)
            manifest = prepare_corpus(snapshot, args.output)
        elif args.command == "rebuild":
            manifest = prepare_corpus(read_snapshot(args.corpus), args.output)
        else:
            manifest = verify_corpus(args.corpus)
    except (OSError, ValueError) as error:
        parser.exit(1, f"error: {error}\n")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
