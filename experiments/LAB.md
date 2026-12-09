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
  tests/retrieval/test_dense.py \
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

## Measure BGE-M3 in the ML service on Windows

Use the Native Windows PowerShell setup above. Run from `$Lab\project` with
Python 3.12. For this run, copy the combined development benchmark inputs to
`$Lab\benchmark` as `cases.jsonl` and the matching frozen `manifest.json`. Use
the frozen set from the routing comparison with 34 answerable dev questions.
Every evaluation below selects `--split dev`. Keep the original split labels.

If installing from the network, use the project lock. The `dense` extra selects
the CUDA 12.8 PyTorch wheel on Windows x86-64. If the lab is offline, prepare
the Windows wheel kit above using `uv export --locked --extra dense --extra parquet
--group dev --no-emit-project --no-hashes` for the dependency input on the Mac.
Use the resulting lock-matched wheel kit in the offline setup.

```powershell
if (-not $Offline) {
    & $Uv sync --locked --python 3.12 --extra dense --extra parquet --group dev
    if ($LASTEXITCODE -ne 0) { throw 'Locked dense environment installation failed' }
}
$Python = (Resolve-Path .venv\Scripts\python.exe).Path
$env:HF_HUB_OFFLINE = '1'
$env:PYTHONUTF8 = '1'
$Core = "$Lab\core"
$Bench = "$Lab\benchmark"
$Cases = "$Bench\cases.jsonl"
$Revision = '5617a9f61b028005a4858fdac845db406aefb181'
$ModelDir = "$Lab\hf\hub\models--BAAI--bge-m3\snapshots\$Revision"
# If your snapshot is in the USB cache, use:
# $ModelDir = "$Bundle\hf-cache\models--BAAI--bge-m3\snapshots\$Revision"
$Expected = 'b5e0ce3470abf5ef3831aa1bd5553b486803e83251590ab7ff35a117cf6aad38'
if ((Get-FileHash "$ModelDir\pytorch_model.bin" -Algorithm SHA256).Hash -ne $Expected) {
    throw 'The local BGE-M3 snapshot does not match the pinned weight'
}
$Run = Join-Path $Lab ('runs\service-dense-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
New-Item -ItemType Directory -Path $Run -Force | Out-Null
$Vectors = "$Run\core-vectors"
& $Python -m experiments.gpu_check | Tee-Object -FilePath "$Run\gpu_check.txt"
$GpuReady = $LASTEXITCODE -eq 0
$BuildDevice = if ($GpuReady) { 'cuda' } else { 'cpu' }
& $Python -m huquqim_ml.cli build-vectors $Core $Vectors --dense $ModelDir --dense-device $BuildDevice
if ($LASTEXITCODE -ne 0) { throw 'Corpus vector build failed' }
```

The build writes `passages.f32`, `chunks.jsonl`, and `metadata.json`. Use the same
vector directory for CPU and GPU queries. The model is loaded offline from the
local snapshot. The 12 GB RAM machine only needs one BGE-M3 process at a time.
Keep the answer model and other model servers stopped for this retrieval run.
[Pinned model weight metadata](https://huggingface.co/BAAI/bge-m3/blob/5617a9f61b028005a4858fdac845db406aefb181/pytorch_model.bin)

Run the dense parity checks before comparing latency or choosing a mode. On the
34 answerable dev questions, dense `--journey-scope none` should be near
**19/25/33** at ranks 1/5/20. Dense `--journey-scope oracle` must be within one
question at each cutoff of **21/29/33**, the BGE-M3 lab result from
`finetune_ict --epochs 0` on the journey-scoped corpora. If the oracle check
misses, stop and report the dense reports, observed counts, and device. The
service encoder stack differs from the earlier lab stack, so resolve the parity
gap before using these runs to choose a mode.

```powershell
$Devices = if ($GpuReady) { @('cuda', 'cpu') } else { @('cpu') }
$Scopes = @('predicted', 'oracle')
foreach ($Scope in (@('none') + $Scopes)) {
    & $Python -m huquqim_ml.cli evaluate $Core $Cases "$Run\bm25-$Scope" `
        --benchmark $Bench --split dev --retrieval-only --retriever bm25 --journey-scope $Scope
    if ($LASTEXITCODE -ne 0) { throw "BM25 $Scope failed" }
}
foreach ($Device in $Devices) {
    foreach ($Mode in @('dense', 'hybrid')) {
        $ModeScopes = if ($Mode -eq 'dense') { @('none', 'oracle', 'predicted') } else { $Scopes }
        foreach ($Scope in $ModeScopes) {
            $Out = "$Run\$Mode-$Scope-$Device"
            & $Python -m huquqim_ml.cli evaluate $Core $Cases $Out `
                --benchmark $Bench --split dev --retrieval-only --retriever $Mode `
                --vectors $Vectors --dense-model-dir $ModelDir --dense-device $Device `
                --journey-scope $Scope
            if ($LASTEXITCODE -ne 0) { throw "$Mode $Scope $Device failed" }
            $Report = Get-Content "$Out\report.json" -Raw | ConvertFrom-Json
            if ($Mode -eq 'dense' -and $Scope -ne 'predicted') {
                $Hits = @(foreach ($Cutoff in @(1, 5, 20)) {
                    $Metric = $Report.summary.retrieval.PSObject.Properties["coverage@$Cutoff"].Value
                    if ($Metric.n -ne 34 -or $null -eq $Metric.value) {
                        throw "Unexpected dense dev denominator. Report $Out\report.json."
                    }
                    [int][Math]::Round($Metric.value * $Metric.n)
                })
                Write-Host "Dense $Scope $Device top1/5/20 $($Hits -join '/')"
                if ($Scope -eq 'oracle') {
                    $Expected = @(21, 29, 33)
                    for ($i = 0; $i -lt $Expected.Count; $i++) {
                        if ([Math]::Abs($Hits[$i] - $Expected[$i]) -gt 1) {
                            throw "Dense oracle parity missed. Stop and report $Out\report.json."
                        }
                    }
                }
            }
            $Report.summary.retrieval.latency_seconds | Format-List
        }
    }
}
```

Check `report.json` for coverage at 1/5/20 and `summary.retrieval.latency_seconds`
for p50, p95, and the sample count. Each case in `cases.jsonl` records its own
`retrieval_seconds`. This measures serial search, including query encoding and
fusion where enabled, after model loading. The first query is included. BM25
runs once per scope because it uses the CPU in every configuration. The
retrieval budget is p95 ≤ 0.5 seconds. Full pipeline latency, including
generation, has its own 10-second gate and needs a separate measurement.

To exercise the packaged service on the same machine, put a validated public
LexUZ evidence release export under `$Lab\release`. The service uses the
`related` evidence scope, so check that it contains the acts in the dev cases.
In the same PowerShell window, build the release package and start one mode
at a time. Keep the package when switching modes.

```powershell
$ReleaseManifest = Get-Content "$Lab\release\manifest.json" -Raw | ConvertFrom-Json
$env:HUQUQIM_RELEASE_ID = $ReleaseManifest.release_id
$env:HUQUQIM_INDEX_DIR = "$Run\release-index"
& $Python -m huquqim_ml.cli build-index "$Lab\release" $env:HUQUQIM_INDEX_DIR `
    --dense $ModelDir --dense-device $BuildDevice
if ($LASTEXITCODE -ne 0) { throw 'Release index build failed' }
$env:HUQUQIM_INDEX_MANIFEST_SHA256 = (Get-FileHash "$env:HUQUQIM_INDEX_DIR\manifest.json" -Algorithm SHA256).Hash.ToLower()
$env:HUQUQIM_DENSE_MODEL_DIR = $ModelDir
$env:HUQUQIM_DENSE_DEVICE = $BuildDevice
$env:HUQUQIM_RETRIEVER = 'hybrid'
$env:HUQUQIM_SERVICE_TOKEN = "lab-$([guid]::NewGuid())"
Remove-Item Env:HUQUQIM_MODEL_BASE_URL -ErrorAction SilentlyContinue
$Server = Start-Process $Python -ArgumentList @(
    '-m', 'uvicorn', 'huquqim_ml.serve:create_app_from_env', '--factory',
    '--host', '127.0.0.1', '--port', '8100'
) -NoNewWindow -PassThru
```

Wait for Uvicorn to report that startup completed, then run the following in the
same window. It makes one warm-up request, times each dev request in series,
and reports HTTP status counts and p50/p95 in seconds. A deadline or empty
scope is still a request to investigate. Repeat after changing
`HUQUQIM_RETRIEVER` and `HUQUQIM_DENSE_DEVICE` and starting a fresh server using
the previous command. The HTTP numbers include request and response overhead.

```powershell
$env:HUQUQIM_LAB_CASES = $Cases
$Timing = "$Run\http-${env:HUQUQIM_RETRIEVER}-${env:HUQUQIM_DENSE_DEVICE}.json"
try {
@'
import json
import math
import os
from collections import Counter
from pathlib import Path
from time import perf_counter

import httpx

cases = []
with Path(os.environ["HUQUQIM_LAB_CASES"]).open(encoding="utf-8") as source:
    for line in source:
        case = json.loads(line)
        if case["benchmark"]["split"] == "dev":
            cases.append(case)

def request(client, case):
    return client.post("/internal/v1/analyze", json={
        "request_id": case["id"], "release_id": os.environ["HUQUQIM_RELEASE_ID"],
        "locale": case["locale"], "question": case["question"], "facts": [], "top_k": 20,
    })

with httpx.Client(base_url="http://127.0.0.1:8100", trust_env=False, timeout=3,
                  headers={"Authorization": "Bearer " + os.environ["HUQUQIM_SERVICE_TOKEN"]}) as client:
    client.get("/readyz").raise_for_status()
    warmup = request(client, cases[0])
    warmup.raise_for_status()
    revision = warmup.json()["retrieval_revision"]
    seconds, statuses, empty = [], Counter(), 0
    for case in cases:
        started = perf_counter()
        response = request(client, case)
        seconds.append(perf_counter() - started)
        statuses[response.status_code] += 1
        if response.status_code == 200 and not response.json()["candidates"]:
            empty += 1
seconds.sort()
print(json.dumps({"n": len(seconds), "status_counts": statuses,
                  "empty_candidates": empty, "retrieval_revision": revision,
                  "p50": seconds[math.ceil(len(seconds) * 0.50) - 1],
                  "p95": seconds[math.ceil(len(seconds) * 0.95) - 1]}))
'@ | & $Python - | Tee-Object -FilePath $Timing
} finally {
    Stop-Process -Id $Server.Id
    Remove-Item Env:HUQUQIM_SERVICE_TOKEN
}
```

Bring back the GPU check, evaluation reports and case results, and HTTP timing
JSON. Retain BM25 as the service default while these measurements are pending.

### Broad corpus: questions outside wages and purchases

The `broad` corpus adds 23 laws to the 6 core acts (5,371 articles in total), so
general questions about traffic fines, pensions, citizenship, tax or school have
their law in the index. The lab PC has no LexUZ export, so build it on the Mac and
copy the folder (about 22 MB) to `$Lab\broad`:

```bash
uv run --locked --extra parquet python -m huquqim_ml.cli prepare \
  --source ../lex_uz_data/data/hf_parquet --raw-root ../lex_uz_data/data/raw \
  --corpus broad /path/to/usb/broad
```

On the lab PC, build its vectors and score the 39 general dev questions in
`experiments/questions/general-domains-v1.jsonl` (AI-written, unreviewed, dev only).
They are not part of the frozen benchmark, so run them through the library rather
than `evaluate --benchmark`:

```powershell
$Broad = "$Lab\broad"
$BroadVectors = "$Run\broad-vectors"
& $Python -m huquqim_ml.cli build-vectors $Broad $BroadVectors --dense $ModelDir --dense-device $BuildDevice
if ($LASTEXITCODE -ne 0) { throw 'broad vector build failed' }
```

Then score each retriever on the general questions:

```powershell
$General = "experiments\questions\general-domains-v1.jsonl"
@'
import json, sys
from collections import defaultdict
from pathlib import Path
from huquqim_ml.evaluation import evaluate, load_cases
broad, vectors, model_dir, device, general = sys.argv[1:6]
cases, _ = load_cases(Path(general))
for retriever in ("bm25", "dense", "hybrid"):
    dense = {} if retriever == "bm25" else {"vectors": Path(vectors), "model_dir": Path(model_dir), "dense_device": device}
    run = evaluate(Path(broad), cases, top_k=20, journey_scope="none", retriever=retriever, **dense)
    rows = [r for r in run.results if r.evidence_groups]
    groups = defaultdict(list)
    for r in rows:
        groups["all"].append(r); groups[r.benchmark["input_locale"]].append(r); groups[r.benchmark["family_id"]].append(r)
    print(json.dumps({retriever: {name: [sum(r.covered_at[k] for r in rs) for k in (1, 5, 20)] + [len(rs)]
                                  for name, rs in sorted(groups.items())}}, ensure_ascii=False))
'@ | & $Python - $Broad $BroadVectors $ModelDir $BuildDevice $General | Tee-Object -FilePath "$Run\broad-general.jsonl"
```

Each line gives, per group, the questions covered at ranks 1, 5 and 20 and the group
size. Compare with the BM25 baseline measured on the Mac: **4/9/15** of 39 at ranks
1/5/20, and **0** of the 9 Russian questions in the top 20. Report the result per
domain and per input locale; the Russian questions are the clearest test of
dense retrieval, because BM25 cannot match Russian words to Uzbek law text.

### Interview dialogues: can the model ask verifiable questions?

`evaluate-dialogues` plays the 12 scripted dialogues in
`experiments/questions/dialogues-v1.jsonl` against a running chat model in interview
mode (prompt `generate-v3`). Every turn searches again with the answers so far, asks
the model, and verifies the reply; a verified follow-up is answered by a simulated
person from the dialogue's hidden facts, or with "unknown". It needs the broad corpus.

Start the model server yourself first (LM Studio on the Mac, or the lab's server) and
check it answers on its `/v1/models` endpoint. Then, on the Mac for an early signal:

```bash
uv run python -m huquqim_ml.cli evaluate-dialogues \
  "$BROAD" experiments/questions/dialogues-v1.jsonl "runs/dialogues-$(date +%Y%m%d-%H%M)" \
  --base-url http://localhost:1234/v1 --model qwen/qwen3.5-9b --server lmstudio \
  --max-questions 3 --top-k 8
```

On the lab PC (PowerShell), with the model served on an OpenAI-compatible endpoint:

```powershell
& $Python -m huquqim_ml.cli evaluate-dialogues $Broad experiments\questions\dialogues-v1.jsonl "$Run\dialogues-bm25" `
  --base-url http://localhost:8000/v1 --model $ModelName --server vllm `
  --max-questions 3 --top-k 8 --hardware "lab GPU"
```

Add `--retriever hybrid --vectors $BroadVectors --dense-model-dir $ModelDir --dense-device cuda`
for a second run with dense retrieval. Run one heavy GPU job at a time.

Add `--plan` for a third run that also asks for an action plan every turn (prompt
`generate-v4`), and `--procedure-cards cards.jsonl` once the lawyer's cards exist (one
JSON object per line: `domain`, `card_id`, `title`, `text`). Without cards a plan can
only cite law text, so expect few `where_to_submit` steps. `summary.plan` reports how
many proposed steps survived verification and why the others were dropped
(`unsupported_number` means the step named a number its quote does not contain).

Read `report.json` → `summary`:

| Field | Gate |
|---|---|
| `follow_ups.verified_rate` | ≥ 0.90: questions whose condition quote passed |
| `follow_ups.repeat_rate` | ≤ 0.05: questions about a condition already asked |
| `follow_ups.dropped` | why questions failed (`quote_not_found`, `apostrophe_mismatch`, …) |
| `claim_quote_pass_rate` | should not fall below the single-turn Generate run |
| `retrieval.covered_first_turn` / `covered_last_turn` | whether answers helped search |
| `turn_seconds.p95` | ≤ 10 s per turn on the lab GPU |

Only dialogues of `--split` (default `dev`) are played. Dialogues with `"split": "test"`
are sealed: `--split test` also needs `--use-sealed-test`, and is meant for one final check
of a frozen prompt and pipeline, never for tuning. Do not read test turns to pick fixes.

`gate.passed` combines the first two. The dialogues are unreviewed drafts, so a pass
is a go-ahead for the Go team to build the screens, not a promotion result.
`turns.jsonl` holds every turn, including each question, its condition passage and
the simulated answer; read a few by hand before trusting the numbers.

### Track runs in MLflow (optional)

Add `--mlflow` to `evaluate` or `evaluate-dialogues` to log the run to the local store
`mlflow.db` (or `$MLFLOW_TRACKING_URI`). Results are identical with or without it; if
MLflow is missing or unreachable the run warns once and carries on. Experiments are
comparison boundaries, so the default depends only on the command:

| Command | Experiment |
|---|---|
| `evaluate --retrieval-only` | `huquqim/retrieval/benchmark` |
| `evaluate` | `huquqim/answer/benchmark` |
| `evaluate-dialogues` | `huquqim/interview/dialogues` |
| fine-tuning (`training_run`) | `huquqim/retrieval/ict-finetune` |

Retriever, checkpoint, model, prompt version and split are run parameters and tags.
Each run carries `lineage/manifest.json` (commit, dirty state, data digests, config
digest, Python, `uv.lock` digest, package versions), `config/resolved_config.json`,
`evaluation/report.json` and `evaluation/validation_report.json`. `validation.status`
is fail-closed (`passed`, `rejected`, `incomplete`, `no_gates`), and
`promotion.eligible` requires a clean commit, reviewed labels, a hypothesis and passed
gates. An LLM candidate also needs a digest of its weights. Use `--hypothesis` for one
line of up to 300 characters about the experiment. Keep case details and personal
information out of it. Use `--llm-weights` with the exact file or directory loaded by
the server. The directory digest covers relative filenames and file content. LM Studio's
native model catalog supplies quantization and format when available.

Logging the test split needs `--log-sealed-test` for `evaluate` and `--use-sealed-test`
for `evaluate-dialogues`.

```bash
uv run --extra tracking mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001
uv run --extra tracking python -m huquqim_ml.cli compare-to-baseline \
  --candidate "$CANDIDATE_RUN" --baseline "$BASELINE_RUN" \
  --metrics verified_rate,false_referral_rate,risk_recall
```

Run the comparison on the same split, benchmark and protocol. The command writes
`evaluation/baseline_comparison.json` to the candidate run. For rates, it resamples
matched cases or whole dialogues and reports a 95% interval for candidate minus
baseline. Older runs with aggregate metrics alone can show the observed difference.
The candidate's risk recall is checked against 0.98 even when the metric list omits it.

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
