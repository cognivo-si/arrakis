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

# ---------------------------------------------------------------- local demo (web + API + ML + Qwen)
# make huquqim-ai [HYBRID=1] [SIGN_IN=true] [OPEN=0] [ML_PORT=8082 API_PORT=8090 WEB_PORT=3002]
DEMO := $(CURDIR)/demo
export HYBRID SIGN_IN OPEN ML_PORT API_PORT WEB_PORT FULL DENSE_DEVICE HUQUQIM_DATA

.PHONY: huquqim-ai huquqim-ai-stop huquqim-ai-restart huquqim-ai-status huquqim-ai-test \
        huquqim-ai-logs huquqim-ai-hybrid-index

huquqim-ai:               ## start everything and open the app
	@bash $(DEMO)/up.sh

huquqim-ai-stop:          ## stop the ML service, API and web app started by make
	@bash $(DEMO)/down.sh

huquqim-ai-restart: huquqim-ai-stop huquqim-ai

huquqim-ai-status:        ## what is running
	@bash $(DEMO)/status.sh

huquqim-ai-test:          ## end-to-end checks (FULL=1 adds one real answer)
	@bash $(DEMO)/smoke.sh

huquqim-ai-logs:          ## follow the service logs
	@tail -n 20 -f .huquqim-run/ml.log .huquqim-run/api.log .huquqim-run/web.log

huquqim-ai-hybrid-index:  ## one-time bge-m3 index for HYBRID=1 (15-40 min; quit LM Studio first)
	@bash -c 'source $(DEMO)/lib.sh && \
	  [ -f "$$BM25_INDEX/manifest.json" ] || die "run make huquqim-ai once first"; \
	  uv run --locked --extra dense python -m huquqim_ml.cli build-index \
	    "$$ML_RELEASE" "$$HYBRID_INDEX" --dense "$$ENCODER" --dense-device "$${DENSE_DEVICE:-mps}"'
