"""Run the ICT training experiment from its existing Git revision."""

import argparse
import json
import subprocess
import sys
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT.parent / "huquqim-ai-data"
CORPUS = "lexuz/core/sha256-6a8afa345528c5bbbc1ad9b002b317b633942c461c6b9a319ace694bf28b8e8b"
REVISION = "experiment/ict-finetune"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    data_root = args.data_root.resolve()
    corpus = data_root / CORPUS
    if not (corpus / "manifest.json").is_file():
        parser.error(f"prepared core corpus not found: {corpus}")
    revision = subprocess.check_output(
        ["git", "-C", str(ROOT), "rev-parse", "--verify", f"{REVISION}^{{commit}}"],
        text=True,
    ).strip()
    output_root = data_root / "training-runs"
    output_root.mkdir(parents=True, exist_ok=True)
    output = Path(mkdtemp(prefix="ict-", dir=output_root))
    print(f"Training source revision: {revision}", flush=True)
    print(f"Output directory: {output}", flush=True)

    with TemporaryDirectory(prefix="huquqim-ict-") as directory:
        source = Path(directory)
        archive = source / "source.tar"
        with archive.open("wb") as handle:
            subprocess.run(
                ["git", "-C", str(ROOT), "archive", revision],
                stdout=handle,
                check=True,
            )
        with tarfile.open(archive) as bundle:
            bundle.extractall(source, filter="data")
        command = ["uv", "run", "--locked", "--extra", "parquet"]
        if not args.dry_run:
            command += [
                "--with",
                "torch==2.9.1",
                "--with",
                "sentence-transformers==5.1.2",
                "--with",
                "transformers==4.57.6",
            ]
        command += [
            "python",
            "-m",
            "experiments.finetune_ict",
            str(corpus),
            "tests/fixtures/core_benchmark",
            str(output / "result"),
            "--device",
            args.device,
            "--epochs",
            str(args.epochs),
            "--seed",
            "13",
            "--holdout-fraction",
            "0.1",
        ]
        if args.dry_run:
            command.append("--dry-run")
        else:
            command.append("--save-model")
        (output / "source.json").write_text(
            json.dumps(
                {
                    "git_commit": revision,
                    "device": args.device,
                    "epochs": args.epochs,
                    "dry_run": args.dry_run,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        subprocess.run(command, cwd=source, check=True)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        print(f"ICT experiment failed with exit code {error.returncode}", file=sys.stderr)
        raise SystemExit(error.returncode) from error
