"""Deterministic JSON encoding, hashing and write-once directories."""

import json
from collections.abc import Iterable, Mapping
from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import TemporaryDirectory


def json_line(value: object) -> bytes:
    """Encode one value as a stable UTF-8 JSON line with sorted keys."""
    return (json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")


def json_lines(values: Iterable[object]) -> bytes:
    """Encode values as JSON Lines."""
    return b"".join(json_line(value) for value in values)


def sha256_hex(content: bytes) -> str:
    return sha256(content).hexdigest()


def check_new_output(output: Path) -> None:
    """Fail before slow work starts if ``output`` already exists."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"output already exists: {output}")


def write_new_directory(output: Path, files: Mapping[str, bytes]) -> None:
    """Create ``output`` containing exactly ``files``, atomically.

    Raises ``FileExistsError`` instead of replacing anything at ``output``. Missing parent
    directories are created.
    """
    check_new_output(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / output.name
        staged.mkdir()
        for name, content in files.items():
            (staged / name).write_bytes(content)
        staged.rename(output)


def file_sha256(path: Path) -> str | None:
    """SHA-256 of a file's bytes, or None when it does not exist."""
    if not path.is_file():
        return None
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()
