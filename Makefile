.PHONY: install lint format typecheck test check mlflow-up retrieval-baseline train train-dry-run

install:
	uv sync --locked --extra parquet --extra tracking --extra serve --group dev

lint:
	uv run --locked ruff check .

format:
	uv run --locked ruff format --check .

typecheck:
	uv run --locked mypy

test:
	uv run --locked pytest

check: lint format typecheck test

mlflow-up:
	@echo "cd infra/mlflow && docker compose up -d --build"

DEVICE ?= cpu

retrieval-baseline:
	uv run --locked --extra dense python experiments/retrieval_comparison.py --device "$(DEVICE)"

EPOCHS ?= 2

train-dry-run:
	uv run --locked python experiments/run_ict_training.py --dry-run --device "$(DEVICE)" --epochs "$(EPOCHS)"

train:
	uv run --locked python experiments/run_ict_training.py --device "$(DEVICE)" --epochs "$(EPOCHS)"
