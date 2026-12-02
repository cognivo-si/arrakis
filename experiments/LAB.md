# LexUZ dense retrieval lab runbook

Use the lab's x86-64 PC and Python 3.12. The run uses the pinned public LexUZ
`core` corpus and generated development questions. It measures setup and speed.
The frozen benchmark is unreviewed and has three answerable development cases.

## Pack the USB on your Mac

Run from the repository root after the lab PR has merged. Replace the USB volume
name. Use a drive that supports files over 4 GB if you pack Qwen 4B weights.
The archive allowlist includes the project, the lab experiments, and their tests.

```bash
usb=/Volumes/YOUR_USB
bundle="$usb/huquqim-lab-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir "$bundle"
git fetch origin
git rev-parse origin/main > "$bundle/project-revision.txt"
git archive --format=zip --prefix=project/ --output="$bundle/project.zip" origin/main \
  README.md Makefile pyproject.toml uv.lock src \
  experiments/LAB.md experiments/gpu_check.py experiments/retrieval_dense.py \
  experiments/retrieval_vocabulary.py experiments/retrieval_synonyms.json \
  tests/__init__.py tests/factories.py tests/fixtures tests/common tests/corpus \
  tests/analyze tests/generate tests/evaluation tests/test_cli.py tests/test_package.py \
  tests/retrieval/__init__.py tests/retrieval/test_analyzers.py tests/retrieval/test_bm25.py \
  tests/retrieval/test_gpu_check.py tests/retrieval/test_release.py \
  tests/retrieval/test_vocabulary_experiment.py
corpus=../huquqim-ai-data/lexuz/core/sha256-6a8afa345528c5bbbc1ad9b002b317b633942c461c6b9a319ace694bf28b8e8b
cp -R "$corpus" "$bundle/core"
```

The roughly 7.5 MB corpus should contain `manifest.json`, `snapshot.json`,
`provisions.jsonl`, and `search.jsonl` directly under `$bundle/core`. The ZIP
contains tracked files from the allowlist and carries no Git credentials.
The lab PC needs no GitHub sign-in.

Prepare the package lists on the Mac while you have internet. The target-specific
resolutions combine the project lock's runtime and test dependencies with the
CUDA stack. The two official indexes are the PyTorch CUDA 12.8 index and PyPI.

```bash
scratch=$(mktemp -d)
unzip -q "$bundle/project.zip" -d "$scratch"
cu128=https://download.pytorch.org/whl/cu128
pypi=https://pypi.org/simple
uv export --project "$scratch/project" --locked --no-emit-project --extra parquet \
  --group dev --no-hashes --format requirements.txt -o "$scratch/base.txt"
cat > "$scratch/dense.in" <<'REQ'
torch==2.9.1+cu128
sentence-transformers==5.1.2
transformers==4.57.6
REQ
for target in x86_64-pc-windows-msvc x86_64-unknown-linux-gnu; do
  uv pip compile "$scratch/base.txt" "$scratch/dense.in" --python-version 3.12 \
    --python-platform "$target" --only-binary :all: --index "$cu128" \
    --default-index "$pypi" --index-strategy unsafe-best-match \
    --output-file "$bundle/requirements-$target.txt"
done
```

Resolution on the Mac selected `torch==2.9.1+cu128` for both targets. The CPython
3.12 wheels were `torch-2.9.1+cu128-cp312-cp312-win_amd64.whl` and
`torch-2.9.1+cu128-cp312-cp312-manylinux_2_28_x86_64.whl`. GPU execution is checked
on the lab PC. [PyTorch wheel index](https://download.pytorch.org/whl/cu128/torch/)

### Offline option

Pack this option if lab internet is uncertain. Allow time and disk space for both
wheel directories and the model weights. Use the model table in `retrieval_dense.py`
to pre-cache the pinned files. Keep just `DEFAULT_MODEL` in `chosen` for the smallest
USB kit, or change the list to `list(DENSE_MODELS)` to pack all six. BGE-M3's pinned
revision publishes only `pytorch_model.bin` (about 2.3 GB), so the snippet fetches that
file for it and safetensors for the others.

```bash
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
(cd "$scratch/project" && uv run --no-project --with 'huggingface-hub==0.36.0' \
  python - "$bundle/hf-cache" <<'PY'
from pathlib import Path
import sys

from huggingface_hub import snapshot_download
from experiments.retrieval_dense import DEFAULT_MODEL, DENSE_MODELS

cache = Path(sys.argv[1])
chosen = [DEFAULT_MODEL]
for model in chosen:
    spec = DENSE_MODELS[model]
    snapshot = cache / ('models--' + model.replace('/', '--')) / 'snapshots' / spec.revision
    weights = ['*.safetensors'] if spec.safetensors else ['pytorch_model.bin']
    snapshot_download(
        model, revision=spec.revision, local_dir=snapshot, token=False,
        allow_patterns=['*.json', '*.model', '*.txt', '*.vocab', '*.tiktoken', *weights],
        ignore_patterns=['onnx/*', 'openvino/*'],
    )
PY
)
```

This builds the revision-specific Hub snapshot directory with regular files on the
USB. At the lab, point `HF_HUB_CACHE` at that directory's `hf-cache` root and set
`HF_HUB_OFFLINE=1`. [Hub snapshot and offline behavior](https://huggingface.co/docs/huggingface_hub/guides/manage-cache)

For a machine without internet, also bring uv, portable CPython, and the wheel packs.
Run these on the Mac in the same shell. The Linux pack targets glibc 2.28 or newer.

```bash
uv_version=$(uv --version | awk '{print $2}')
curl -fL "https://github.com/astral-sh/uv/releases/download/$uv_version/uv-x86_64-pc-windows-msvc.zip" \
  -o "$bundle/uv-win.zip"
curl -fL "https://github.com/astral-sh/uv/releases/download/$uv_version/uv-x86_64-unknown-linux-gnu.tar.gz" \
  -o "$bundle/uv-linux.tar.gz"
catalog=$(uv python list 3.12 --all-platforms --all-arches --only-downloads --show-urls)
win_py=$(printf '%s\n' "$catalog" | awk '$1 ~ /^cpython-3\.12\..*-windows-x86_64-none$/ {print $2; exit}')
linux_py=$(printf '%s\n' "$catalog" | awk '$1 ~ /^cpython-3\.12\..*-linux-x86_64-gnu$/ {print $2; exit}')
curl -fL "$win_py" -o "$bundle/python-win.tar.gz"
curl -fL "$linux_py" -o "$bundle/python-linux.tar.gz"

pack_wheels() {
  target=$1
  shift
  uvx --from 'pip==25.3' pip download --no-deps --only-binary=:all: \
    --python-version 3.12 --implementation cp --abi cp312 \
    --index-url "$pypi" --extra-index-url "$cu128" "$@" \
    --dest "$bundle/wheels-$target" --requirement "$bundle/requirements-$target.txt"
}
pack_wheels x86_64-pc-windows-msvc --platform win_amd64
pack_wheels x86_64-unknown-linux-gnu --platform manylinux_2_28_x86_64 \
  --platform manylinux_2_27_x86_64 --platform manylinux_2_17_x86_64 \
  --platform manylinux2014_x86_64 --platform manylinux2010_x86_64 --platform linux_x86_64
```

## Rehearse on the Mac

Run this in the same shell after packing, before you leave. It checks that the ZIP's
test allowlist is complete and, when you packed the offline option, that the USB model
cache loads with the network switched off. It uses the Mac CPU and the E5-small cache.

```bash
(cd "$scratch/project" && uv run --locked --extra parquet pytest)
(cd "$scratch/project" && HF_HUB_CACHE="$bundle/hf-cache" HF_HUB_OFFLINE=1 \
  uv run --locked --with 'sentence-transformers==5.1.2' --with 'transformers==4.57.6' \
  python -m experiments.retrieval_vocabulary "$bundle/core" tests/fixtures/core_benchmark \
  --dense-device cpu > "$scratch/rehearsal.json")
python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["dense"]["revision"])' \
  "$scratch/rehearsal.json"
```

Expect pytest to pass and the last command to print E5-small's pinned revision. If
loading fails with an offline or missing-file error, repack the cache before the lab.
Delete `$scratch` afterwards.

## Set up the lab PC

In PowerShell, run `nvidia-smi` to identify the GPU and driver, then `wsl --list
--verbose` to see installed Linux distributions and their WSL versions. Follow the
native Windows path if a usable WSL2 distro is unavailable. For WSL2, use the lab's
Windows NVIDIA driver and check that `nvidia-smi` works inside the distro.
[Microsoft WSL instructions](https://learn.microsoft.com/en-us/windows/wsl/install) ·
[NVIDIA CUDA on WSL](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)

### Get the code from GitHub instead of the USB

The repository is private. If the lab PC has internet, download the code with a
short-lived token and bring only the `core` corpus and requirements on the USB or as a
small kit. Create a fine-grained token limited to `cognivo-ai/arrakis` with
**Contents: Read-only** and a one-day expiry. Never type the token into a command
line, where PowerShell history keeps it.

Run each step separately. Paste the first line alone, then paste the token with a
right-click and press Enter. Pasting several lines at once makes `Read-Host` swallow
the next line instead of the token.

```powershell
$env:GH_TOKEN = Read-Host 'Paste GitHub token'
```

```powershell
$env:GH_TOKEN.Length   # about 93 for a fine-grained token; 0 means nothing was pasted
```

```powershell
$Lab = Join-Path $env:TEMP ('huquqim-lab-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
New-Item -ItemType Directory -Path $Lab | Out-Null
curl.exe -fL -H "Authorization: Bearer $env:GH_TOKEN" -o "$Lab\source.zip" `
    "https://api.github.com/repos/cognivo-ai/arrakis/zipball/main"
Remove-Item Env:GH_TOKEN
Expand-Archive "$Lab\source.zip" -DestinationPath "$Lab\source"
Move-Item (Get-ChildItem "$Lab\source" -Directory | Select-Object -First 1).FullName "$Lab\project"
```

The archive keeps the repository's LF line endings, so the frozen benchmark digest
matches. Then follow the native Windows steps below, skipping the `New-Item` and
`Expand-Archive "$Bundle\project.zip"` lines because `$Lab\project` already exists.
To fetch one changed file later, use the same token steps with
`https://api.github.com/repos/cognivo-ai/arrakis/contents/<path>?ref=<branch>` and the
header `Accept: application/vnd.github.raw`, then compare the file's SHA-256 with the
value from the Mac.

### Native Windows PowerShell

Set `$Bundle` to the USB kit. Choose `$Offline = $true` if using the offline packs.

```powershell
$Bundle = 'E:\huquqim-lab-REPLACE-ME'
$Offline = $false
$Lab = Join-Path $env:TEMP ('huquqim-lab-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
New-Item -ItemType Directory -Path $Lab | Out-Null
Expand-Archive "$Bundle\project.zip" -DestinationPath $Lab
Copy-Item -Recurse "$Bundle\core" "$Lab\core"
$env:UV_CACHE_DIR = "$Lab\uv-cache"
$env:UV_PYTHON_INSTALL_DIR = "$Lab\managed-python"
$env:HF_HOME = "$Lab\hf"
$env:HF_HUB_DISABLE_IMPLICIT_TOKEN = '1'
$env:DISABLE_SAFETENSORS_CONVERSION = 'true'
$env:PYTHONUTF8 = '1'
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
Set-Location "$Lab\project"
$Target = 'x86_64-pc-windows-msvc'
if ($Offline) {
    Expand-Archive "$Bundle\uv-win.zip" -DestinationPath "$Lab\tools"
    New-Item -ItemType Directory -Path "$Lab\runtime" | Out-Null
    tar -xf "$Bundle\python-win.tar.gz" -C "$Lab\runtime"
    $Uv = (Get-ChildItem "$Lab\tools" -Recurse -Filter uv.exe | Select-Object -First 1).FullName
    & $Uv venv --offline --no-python-downloads --python "$Lab\runtime\python\python.exe" .venv
    & $Uv pip install --offline --no-index --find-links "$Bundle\wheels-$Target" `
        --python .venv\Scripts\python.exe -r "$Bundle\requirements-$Target.txt"
    $env:HF_HUB_CACHE = "$Bundle\hf-cache"
    $env:HF_HUB_OFFLINE = '1'
} else {
    $env:UV_UNMANAGED_INSTALL = "$Lab\tools"
    powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    $Uv = "$Lab\tools\uv.exe"
    & $Uv venv --python 3.12 .venv
    & $Uv pip install --python .venv\Scripts\python.exe `
        --index https://download.pytorch.org/whl/cu128 --default-index https://pypi.org/simple `
        --index-strategy unsafe-best-match -r "$Bundle\requirements-$Target.txt"
}
if ($LASTEXITCODE -ne 0) { throw 'Lab environment installation failed' }
$Python = (Resolve-Path .venv\Scripts\python.exe).Path
$env:PYTHONPATH = (Resolve-Path src).Path
```

[Official uv installer](https://docs.astral.sh/uv/getting-started/installation/)

### WSL2 Bash or native Linux

Use the matching USB mount path, such as `/mnt/e/...` in WSL2, and choose
`offline=1` for the offline packs.

Paste this into an interactive shell. It does not use `set -e`, so a failure does not
close the terminal. Stop and read the message if any command prints an error.

```bash
bundle=/mnt/e/huquqim-lab-REPLACE-ME
offline=0
lab=$(mktemp -d "${TMPDIR:-/tmp}/huquqim-lab.XXXXXXXX")
export UV_CACHE_DIR="$lab/uv-cache" UV_PYTHON_INSTALL_DIR="$lab/managed-python"
export HF_HOME="$lab/hf" HF_HUB_DISABLE_IMPLICIT_TOKEN=1 PYTHONUTF8=1
target=x86_64-unknown-linux-gnu
if [ "$offline" = 1 ]; then
  mkdir "$lab/tools" "$lab/runtime"
  tar -xf "$bundle/uv-linux.tar.gz" -C "$lab/tools"
  tar -xf "$bundle/python-linux.tar.gz" -C "$lab/runtime"
  uv_bin=$(find "$lab/tools" -type f -name uv -print -quit)
  base_python="$lab/runtime/python/bin/python3.12"
else
  export UV_UNMANAGED_INSTALL="$lab/tools"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  uv_bin="$lab/tools/uv"
  "$uv_bin" python install 3.12
  base_python=$("$uv_bin" python find --managed-python 3.12)
fi
"$base_python" -m zipfile -e "$bundle/project.zip" "$lab"
cp -R "$bundle/core" "$lab/core"
cd "$lab/project"
"$uv_bin" venv --offline --no-python-downloads --python "$base_python" .venv
if [ "$offline" = 1 ]; then
  "$uv_bin" pip install --offline --no-index --find-links "$bundle/wheels-$target" \
    --python .venv/bin/python -r "$bundle/requirements-$target.txt"
  export HF_HUB_CACHE="$bundle/hf-cache" HF_HUB_OFFLINE=1
else
  "$uv_bin" pip install --python .venv/bin/python --index https://download.pytorch.org/whl/cu128 \
    --default-index https://pypi.org/simple --index-strategy unsafe-best-match \
    -r "$bundle/requirements-$target.txt"
fi
python="$PWD/.venv/bin/python"
export PYTHONPATH="$PWD/src"
```

## Run and collect results

Run in this order from the extracted `project` directory.

1. Check the GPU. Expect `torch.version.cuda: 12.8`, `torch.cuda.is_available(): True`,
   the RTX device name, `device architecture: sm_120` for an RTX 50-series card, free
   and total memory, and `PASS: CUDA kernels run on sm_120`. The check runs a small
   matrix multiply on the GPU. A failed check exits nonzero and the runs use the CPU.
2. Run pytest. Expect all archived tests to pass. The output and exit code go to
   `pytest.txt`. A failure is recorded but does not stop the experiment runs.
3. Run BM25 on `--split dev`. Expect a write-once output directory containing
   `report.json` and `cases.jsonl`. The report should have four development cases.
4. Run the vocabulary experiment with E5-small first. Each dense run shows model
   load, chunking, passage and query encoding, and elapsed time on the terminal.
   `dev.json` contains one JSON object with model metadata, timings, and rankings.
   Each run also saves its encoded passages to a `vectors` directory, so the models
   can be scored later on a larger reviewed question set without the GPU. The three
   development questions are too few to rank the models; treat this run as a setup,
   speed, and memory test. Run each larger model in a separate process after the
   first run succeeds.

Start Qwen 4B with BF16 and batch size 1. Four billion parameters at two bytes
each are about 8 GB (7.45 GiB) for weights alone. On this run the default passage
chunks contain up to 384 tokens before formatting and special tokens. Peak VRAM
also includes activations, CUDA workspaces, and memory used by the display and
other apps. FP32 weights alone exceed 12 GB. Treat BF16 fit as an estimate until
you run it on the lab PC. [Qwen3 4B model card](https://huggingface.co/Qwen/Qwen3-Embedding-4B)

If the GPU check fails, the commands below still run pytest, BM25, and E5-small
with `--dense-device cpu --dtype float32`. The larger models are opt-in.

### PowerShell commands

```powershell
$Run = Join-Path $Lab ('runs\' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
New-Item -ItemType Directory -Path $Run -Force | Out-Null
$Bench = 'tests\fixtures\core_benchmark'
& $Python experiments\gpu_check.py | Tee-Object -FilePath "$Run\gpu_check.txt"
$Device = if ($LASTEXITCODE -eq 0) { 'cuda' } else { 'cpu' }
& $Python -m pytest | Tee-Object -FilePath "$Run\pytest.txt"
"pytest exit code: $LASTEXITCODE" | Tee-Object -FilePath "$Run\pytest.txt" -Append
& $Python -m huquqim_ml.cli evaluate "$Lab\core" "$Bench\cases.jsonl" "$Run\bm25" `
    --benchmark $Bench --split dev --retrieval-only --analyzer exact
if ($LASTEXITCODE -ne 0) { throw 'BM25 evaluation failed' }

function Run-Dense($Model, $Batch = 32, $Dtype = 'float32') {
    $Slug = $Model.Replace('/', '--')
    $Out = Join-Path $Run ((Get-Date -Format 'yyyyMMdd-HHmmss') + '-' + $Slug)
    New-Item -ItemType Directory -Path $Out | Out-Null
    $Json = & $Python -m experiments.retrieval_vocabulary "$Lab\core" $Bench `
        --dense-device $Device --dense-model $Model --batch-size $Batch --dtype $Dtype `
        --save-vectors "$Out\vectors"
    if ($LASTEXITCODE -ne 0) { throw "Embedding run failed for $Model" }
    [IO.File]::WriteAllLines("$Out\dev.json", [string[]]$Json, [Text.UTF8Encoding]::new($false))
}
Run-Dense 'intfloat/multilingual-e5-small'
```

If `$Device` is `cuda` and E5-small succeeded, run the following one at a time.
When offline, choose only models present in the USB cache.

```powershell
Run-Dense 'intfloat/multilingual-e5-large-instruct' 8 'float16'
Run-Dense 'BAAI/bge-m3' 8 'float16'
Run-Dense 'Snowflake/snowflake-arctic-embed-l-v2.0' 8 'float16'
Run-Dense 'Qwen/Qwen3-Embedding-0.6B' 8 'bfloat16'
Run-Dense 'Qwen/Qwen3-Embedding-4B' 1 'bfloat16'
```

### Bash commands

```bash
run="$lab/runs/$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$run"
bench=tests/fixtures/core_benchmark
"$python" experiments/gpu_check.py | tee "$run/gpu_check.txt"
if [ "${PIPESTATUS[0]}" -eq 0 ]; then device=cuda; else device=cpu; fi
"$python" -m pytest | tee "$run/pytest.txt"
echo "pytest exit code: ${PIPESTATUS[0]}" | tee -a "$run/pytest.txt"
"$python" -m huquqim_ml.cli evaluate "$lab/core" "$bench/cases.jsonl" "$run/bm25" \
  --benchmark "$bench" --split dev --retrieval-only --analyzer exact

run_dense() {
  model=$1
  slug=${model//\//--}
  out="$run/$(date -u +%Y%m%dT%H%M%SZ)-$slug"
  mkdir "$out"
  "$python" -m experiments.retrieval_vocabulary "$lab/core" "$bench" \
    --dense-device "$device" --dense-model "$model" --batch-size "${2:-32}" \
    --dtype "${3:-float32}" --save-vectors "$out/vectors" > "$out/dev.json" \
    || { echo "Embedding run failed for $model" >&2; rm -f "$out/dev.json"; }
}
run_dense intfloat/multilingual-e5-small
```

If `device=cuda` and E5-small succeeded, run these one at a time. When offline,
choose only models present in the USB cache.

```bash
run_dense intfloat/multilingual-e5-large-instruct 8 float16
run_dense BAAI/bge-m3 8 float16
run_dense Snowflake/snowflake-arctic-embed-l-v2.0 8 float16
run_dense Qwen/Qwen3-Embedding-0.6B 8 bfloat16
run_dense Qwen/Qwen3-Embedding-4B 1 bfloat16
```

### Copy results and clean up

Copy the timestamped run directory to the USB. Confirm the USB copy contains
`gpu_check.txt`, `pytest.txt`, the BM25 `report.json` and `cases.jsonl`, and each completed dense
`dev.json` with its `vectors` directory (`passages.f32`, `chunks.jsonl`, `metadata.json`).
The six vector sets together take well under 1 GB. Then leave the lab workspace and remove its dedicated directory,
which contains the extracted repo, corpus, caches, virtual environment, and outputs.

```powershell
Copy-Item -Recurse "$Run" "$Bundle"
Set-Location $env:TEMP
Remove-Item -LiteralPath $Lab -Recurse -Confirm
```

If you used tokens, delete them on GitHub (Settings → Developer settings →
Fine-grained tokens) and Hugging Face (Settings → Access Tokens) before leaving, and
remove any downloaded kit or ZIP files from the shared PC.

```bash
cp -R "$run" "$bundle/"
cd "$HOME"
rm -rI -- "$lab"
```
