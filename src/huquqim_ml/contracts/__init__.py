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


def definition(name: str, definition_name: str) -> dict[str, Any]:
    """Return a schema that validates one named definition of ``<name>.schema.json``."""
    schema = load_schema(name)
    if definition_name not in schema.get("definitions", {}):
        raise KeyError(f"{name}.schema.json has no definition {definition_name}")
    return {
        "$schema": schema["$schema"],
        "$ref": f"#/definitions/{definition_name}",
        "definitions": schema["definitions"],
    }
