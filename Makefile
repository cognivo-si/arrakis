.PHONY: install lint format typecheck test check

install:
	uv sync --locked --extra parquet --extra tracking --group dev

lint:
	uv run --locked ruff check .

format:
	uv run --locked ruff format --check .

typecheck:
	uv run --locked mypy

test:
	uv run --locked pytest

check: lint format typecheck test
