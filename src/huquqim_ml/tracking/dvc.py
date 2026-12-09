"""Read and verify local DVC pointers for run lineage."""

import json
import re
import subprocess
from collections.abc import Mapping
from importlib import import_module
from pathlib import Path

_MD5 = re.compile(r"[0-9a-f]{32}(?:\.dir)?")


def dvc_version(path: Path) -> str | None:
    """Return a pointer hash only when DVC confirms its complete output is unchanged."""
    target = path.resolve()
    for current in (target, *target.parents):
        if not current.name:
            break
        pointer = current.with_name(current.name + ".dvc")
        if not pointer.is_file():
            continue
        try:
            yaml = import_module("yaml")
            try:
                record = yaml.safe_load(pointer.read_text(encoding="utf-8"))
            except yaml.YAMLError:
                return None
            if not isinstance(record, dict) or record.get("wdir", ".") != ".":
                return None
            outputs = record.get("outs")
            if not isinstance(outputs, list) or len(outputs) != 1:
                return None
            output = outputs[0]
            if (
                not isinstance(output, dict)
                or (pointer.parent / output.get("path", "")).resolve() != current
            ):
                return None
            digest = output.get("md5")
            if not isinstance(digest, str) or not _MD5.fullmatch(digest):
                return None
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(pointer.parent),
                    "ls-files",
                    "--error-unmatch",
                    "--",
                    pointer.name,
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(pointer.parent), "diff", "--quiet", "HEAD", "--", pointer.name],
                capture_output=True,
                text=True,
                check=True,
            )
            status = subprocess.run(
                ["dvc", "status", "--json", "--no-updates", str(pointer)],
                cwd=pointer.parent,
                capture_output=True,
                text=True,
                check=True,
            )
            if json.loads(status.stdout) != {}:
                return None
            return digest
        except (OSError, ValueError, TypeError, subprocess.CalledProcessError, ImportError):
            return None
    return None


def data_versions(inputs: Mapping[str, Path | None]) -> dict[str, str | None]:
    """Resolve each supplied input; an absent optional input is omitted."""
    return {name: dvc_version(path) for name, path in inputs.items() if path is not None}
