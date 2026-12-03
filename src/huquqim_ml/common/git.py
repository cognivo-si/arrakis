"""Git and environment identities for run lineage."""

import platform
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from huquqim_ml.common.io import file_sha256

_PACKAGES = ("mlflow", "torch", "transformers", "numpy")


def source_revision(repository: Path) -> dict[str, Any]:
    """Return the Git commit and dirty state of ``repository``, or nulls outside Git."""
    try:
        commit = _git(repository, "rev-parse", "HEAD")
        dirty = bool(_git(repository, "status", "--porcelain", "--untracked-files=no"))
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}
    return {"commit": commit, "dirty": dirty}


def _git(repository: Path, *args: str) -> str:
    completed = subprocess.run(
        ["git", "-C", str(repository), *args], capture_output=True, text=True, check=True
    )
    return completed.stdout.strip()


def environment(repository: Path) -> dict[str, str | None]:
    """Interpreter, platform, ``uv.lock`` digest and key package versions; no host or user."""
    lockfile = next(
        (
            folder / "uv.lock"
            for folder in (repository, *repository.parents)
            if (folder / "uv.lock").is_file()
        ),
        None,
    )
    packages: dict[str, str | None] = {}
    for package in _PACKAGES:
        try:
            packages[f"package.{package}"] = version(package)
        except PackageNotFoundError:
            packages[f"package.{package}"] = None
    return {
        "python": platform.python_version(),
        "system": platform.system(),
        "machine": platform.machine(),
        "lockfile_sha256": None if lockfile is None else file_sha256(lockfile),
    } | packages
