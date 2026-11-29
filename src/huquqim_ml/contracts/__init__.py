"""JSON Schemas for the records this package exchanges with other services."""

import json
from importlib.resources import files
from typing import Any


def load_schema(name: str) -> dict[str, Any]:
    """Return the packaged schema ``<name>.schema.json``, e.g. ``load_schema("provision")``."""
    schema: dict[str, Any] = json.loads(
        (files(__package__) / f"{name}.schema.json").read_text(encoding="utf-8")
    )
    return schema
