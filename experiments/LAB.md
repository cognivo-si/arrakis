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
(cd "$scratch/project" && uv run --locked pytest)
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

## Generate retriever training pairs on Windows

Use the approved `experiment/ict-finetune` version of
`experiments/generate_questions.py`, `experiments/finetune_ict.py`,
`experiments/retrieval_dense.py`, and `experiments/questions/`. If the lab setup
used the main-branch USB archive, pack this overlay on the Mac from the approved
ICT commit. Set `$bundle` as in the packing instructions above.

```bash
ict_revision=REPLACE_WITH_APPROVED_ICT_COMMIT
git archive --format=zip --prefix=project/ --output="$bundle/ict-source.zip" "$ict_revision" \
  experiments/generate_questions.py experiments/finetune_ict.py experiments/retrieval_dense.py \
  experiments/questions tests/fixtures/core_benchmark
```

In PowerShell, keep the lab environment created above. Start the GGUF download
before the GPU work. The overlay can wait until Runs B and C have finished.

```powershell
Set-Location "$Lab\project"
$QRun = Join-Path $Lab ('runs\questions-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
$QFiles = Join-Path $Lab 'qwen-b12919'
New-Item -ItemType Directory -Path $QRun, $QFiles -Force | Out-Null
$GgufName = 'Qwen3.5-9B-Q4_K_M.gguf'
$Gguf = Join-Path $QFiles $GgufName
$QwenRevision = '3885219b6810b007914f3a7950a8d1b469d598a5'
$QwenSha = '03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8'
$env:DISABLE_SAFETENSORS_CONVERSION = 'true'

function Get-PinnedLabFile($Url, $Path, $Sha256) {
    if ((Test-Path -LiteralPath $Path) -and
        ((Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash -eq $Sha256)) {
        return
    }
    curl.exe --fail --location --retry 3 --continue-at - --output "$Path" "$Url"
    if (($LASTEXITCODE -ne 0) -or
        ((Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash -ne $Sha256)) {
        throw "Download or hash check failed for $Path"
    }
}

Get-PinnedLabFile `
    "https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/resolve/$QwenRevision/$GgufName" `
    $Gguf $QwenSha
```

Start the GGUF download first. Let it run in its own PowerShell window while Runs
B and C run in another. The file is 5,680,522,464 bytes (5.68 GB). At 0.7–9 MB/s
allow about 11–135 minutes before retries. A partial file can resume. If the
download is complete and the hash still fails, remove that copy before retrying.
[Pinned GGUF size and hash](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/blob/3885219b6810b007914f3a7950a8d1b469d598a5/Qwen3.5-9B-Q4_K_M.gguf)

### Select and test the CUDA package

Use the 13.5 x64 build if `nvidia-smi` reports CUDA 13.5 or later. Otherwise
try the 12.4 x64 build and continue only if it passes `llama-bench` on the RTX 5070.
The older CUDA build needs compatible PTX to run on Blackwell. Use the matching
runtime ZIP for the selected build. [b12919 release assets and SHA-256 hashes](https://github.com/ggml-org/llama.cpp/releases/expanded_assets/b12919) · [NVIDIA Blackwell compatibility guide](https://docs.nvidia.com/cuda/blackwell-compatibility-guide/index.html)

| CUDA | Windows x64 program | Windows x64 runtime |
| --- | --- | --- |
| 13.5 | `llama-b12919-bin-win-cuda-13.5-x64.zip` (223 MB) | `cudart-llama-bin-win-cuda-13.5-x64.zip` (407 MB) |
| 12.4 | `llama-b12919-bin-win-cuda-12.4-x64.zip` (358 MB) | `cudart-llama-bin-win-cuda-12.4-x64.zip` (373 MB) |

```powershell
$Smi = nvidia-smi.exe | Out-String
$Smi
$CudaVersion = [regex]::Match($Smi, 'CUDA Version:\s*(\d+\.\d+)')
if (!$CudaVersion.Success) { throw 'Could not read the NVIDIA CUDA driver version' }
if ([version]$CudaVersion.Groups[1].Value -ge [version]'13.5') {
    $CudaBuild = '13.5'
    $ProgramSha = '0832c1c67b855f8a6743e56e31d205c7fa1df8f2121efb8cd05da4d9614ed002'
    $RuntimeSha = 'c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba'
} elseif ([version]$CudaVersion.Groups[1].Value -ge [version]'12.4') {
    $CudaBuild = '12.4'
    $ProgramSha = '97af3eac1448a59862cf9138bff59ed681e8ddc8dca057e49d6f0e473e7a2f7b'
    $RuntimeSha = '8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6'
} else {
    throw 'The driver is too old for either CUDA package'
}
$Release = 'https://github.com/ggml-org/llama.cpp/releases/download/b12919'
$ProgramZip = "llama-b12919-bin-win-cuda-${CudaBuild}-x64.zip"
$RuntimeZip = "cudart-llama-bin-win-cuda-${CudaBuild}-x64.zip"
Get-PinnedLabFile "$Release/$ProgramZip" "$QFiles\$ProgramZip" $ProgramSha
Get-PinnedLabFile "$Release/$RuntimeZip" "$QFiles\$RuntimeZip" $RuntimeSha
Expand-Archive "$QFiles\$ProgramZip" -DestinationPath "$QFiles\program" -Force
Expand-Archive "$QFiles\$RuntimeZip" -DestinationPath "$QFiles\runtime" -Force
$Server = Get-ChildItem "$QFiles\program" -Filter llama-server.exe -Recurse |
    Select-Object -First 1
if (!$Server) { throw 'llama-server.exe was not found in the pinned ZIP' }
$Bin = $Server.DirectoryName
Get-ChildItem "$QFiles\runtime" -Filter '*.dll' -Recurse |
    Copy-Item -Destination $Bin -Force
& "$Bin\llama-server.exe" --version
if ($LASTEXITCODE -ne 0) { throw 'llama-server version check failed' }
```

Wait for the GPU training runs to finish. Apply the USB overlay if you packed one,
then run the roughly 30-second CUDA preflight. The exact duration depends on the
GPU and driver.
The output should name the RTX 5070 and give nonzero tokens/s for prompt
processing (`pp512`) and token generation (`tg256`). Check that llama-bench
reports CUDA offload and that `nvidia-smi` shows GPU activity during the test.
A crash or CPU-only result means the selected build failed the preflight.
[Official llama-bench options](https://raw.githubusercontent.com/ggml-org/llama.cpp/b12919/tools/llama-bench/README.md)

```powershell
if (Test-Path -LiteralPath "$Bundle\ict-source.zip") {
    Expand-Archive "$Bundle\ict-source.zip" -DestinationPath $Lab -Force
}
$BenchJson = & "$Bin\llama-bench.exe" -m "$Gguf" -ngl 99 -p 512 -n 256 -r 4 -o json
if ($LASTEXITCODE -ne 0) { throw 'llama-bench GPU preflight failed' }
[IO.File]::WriteAllLines("$QRun\llama-bench.json", [string[]]$BenchJson, [Text.UTF8Encoding]::new($false))
Get-Content -Raw "$QRun\llama-bench.json" | ConvertFrom-Json |
    Format-Table backends, gpu_info, n_gpu_layers, n_prompt, n_gen, avg_ts
```

### Generate candidates, then rank them

1. In the benchmark window, print the two paths for the next window, then start
   llama-server in the foreground. Confirm the output names CUDA and reports
   layer offload. Keep one slot and use the local
   address. Both the server and the generation request disable thinking.
   [llama.cpp b12919 server flags](https://github.com/ggml-org/llama.cpp/blob/b12919/tools/server/README.md)

   ```powershell
   "$Lab\project"
   $QRun
   & "$Bin\llama-server.exe" --model "$Gguf" --alias 'Qwen3.5-9B-Q4_K_M.gguf' `
       --host 127.0.0.1 --port 8080 --n-gpu-layers all --ctx-size 8192 --parallel 1 `
       --batch-size 256 --ubatch-size 128 --jinja --reasoning off
   ```

2. In a second PowerShell window, substitute the two paths printed in the server
   window. If you prepared the offline USB cache, also restore `HF_HUB_CACHE`
   and `HF_HUB_OFFLINE` from the Windows setup. Wait for health, then generate
   50 articles. The holdout settings match the Run D probe.

   ```powershell
   Set-Location 'PASTE_LAB_PROJECT_PATH'
   $Lab = (Resolve-Path ..).Path
   $QRun = 'PASTE_QUESTION_RUN_PATH'
   $Python = (Resolve-Path .venv\Scripts\python.exe).Path
   $Gguf = Join-Path $Lab 'qwen-b12919\Qwen3.5-9B-Q4_K_M.gguf'
   $env:PYTHONPATH = (Resolve-Path src).Path
   $env:HF_HOME = "$Lab\hf"
   $env:HF_HUB_DISABLE_IMPLICIT_TOKEN = '1'
   $env:DISABLE_SAFETENSORS_CONVERSION = 'true'
   $env:PYTHONUTF8 = '1'
   (Invoke-RestMethod -Uri 'http://127.0.0.1:8080/health').status
   & $Python -m experiments.generate_questions generate "$Lab\core" "$QRun\pilot-candidates" `
       --endpoint http://127.0.0.1:8080 --model-file "$Gguf" --articles 50 `
       --holdout-seed 13 --holdout-fraction 0.1
   if ($LASTEXITCODE -ne 0) { throw 'Pilot generation failed' }
   ```

   Expect health `ok`, then `candidates.jsonl`, `generation.json`, and
   `checkpoint.sqlite3`. If generation is interrupted, reuse the same
   command and output directory with `--resume`. Keep the committed checkpoint
   beside its candidate files until ranking finishes.

3. Press **Ctrl+C** in the server window and wait for the prompt to return.
   In the generation window, check the port is closed, then rank the candidates
   with BGE-M3 on CUDA. If the check finds a listener, finish stopping
   llama-server before continuing. The code checks the recorded port too.

   ```powershell
   if (Get-NetTCPConnection -LocalPort 8080 -State Listen -ErrorAction SilentlyContinue) {
       throw 'Port 8080 is still listening'
   }
   & $Python -m experiments.generate_questions roundtrip "$Lab\core" `
       "$QRun\pilot-candidates" "$QRun\pilot-ranked" --dense-device cuda --batch-size 4
   if ($LASTEXITCODE -ne 0) { throw 'Pilot roundtrip failed' }
   Get-Content -Raw "$QRun\pilot-ranked\metadata.json"
   ```

   Send the pilot `filter_counts`, `kept_by_act`, `kept_rank_distribution`,
   `peak_rss_bytes`, and `timings` to the reviewer before the full run. The
   round-trip index contains the full core corpus. It reuses the BGE-M3
   download from Runs B/C if the Hugging Face cache is the same. If it needs
   to fetch the model, its pinned weights add 2.27 GB.
   [Pinned BGE-M3 weights](https://huggingface.co/BAAI/bge-m3/blob/5617a9f61b028005a4858fdac845db406aefb181/pytorch_model.bin)

4. Once the reviewer approves, restart the same server command and run
   generation without `--articles 50`. Stop it again, check the port, then
   run roundtrip in a new folder. A ranking rerun can use the same candidates
   and a fresh ranked output path.

   ```powershell
   & $Python -m experiments.generate_questions generate "$Lab\core" "$QRun\full-candidates" `
       --endpoint http://127.0.0.1:8080 --model-file "$Gguf" `
       --holdout-seed 13 --holdout-fraction 0.1
   if ($LASTEXITCODE -ne 0) { throw 'Full generation failed' }
   ```

   After stopping llama-server with **Ctrl+C**:

   ```powershell
   if (Get-NetTCPConnection -LocalPort 8080 -State Listen -ErrorAction SilentlyContinue) {
       throw 'Port 8080 is still listening'
   }
   & $Python -m experiments.generate_questions roundtrip "$Lab\core" `
       "$QRun\full-candidates" "$QRun\full-ranked" `
       --dense-device cuda --batch-size 4 --target-pairs 5000
   if ($LASTEXITCODE -ne 0) { throw 'Full roundtrip failed' }
   ```

Budget using these estimates with cached weights. Times and memory need
measurement on the lab PC. Monitor total host RAM in Task Manager and VRAM with
`nvidia-smi -l 2` in another window.

| Phase | Time estimate | Process RAM estimate | VRAM estimate |
| --- | --- | --- | --- |
| Qwen generation | 2–5 min for 50 articles. Estimate the full run by multiplying the pilot time by eligible articles / 50, about 1.3–3.3 hours for 1,987 articles at that rate. | 1–4 GiB for llama-server and Python. Windows may also cache the 5.68 GB GGUF file. | 6–9 GiB, including the 5.29 GiB quantized weights and buffers. |
| BGE-M3 roundtrip | 1–5 min for the pilot, including indexing. Allow 2–10 min for a full run. | 3–6 GiB for Python, Torch, and model-load buffers. | 3–6 GiB at batch size 4. |

The reported `peak_rss_bytes` measures the Python process for each phase. Use
Task Manager for the separate llama-server process and overall Windows memory.

### Run D with the kept training pairs

Use the kept pairs plus the 195 supplied training drafts. Keep the
AI-written evaluation drafts in `--exclude-cases`. Use the same probe seed
and fraction as in generation. Start with two epochs and one copy of each
pair per epoch.

```powershell
$Generated = "$QRun\full-ranked\train-questions-gen.jsonl"
$DraftTrain = 'experiments\questions\train-questions-v1.jsonl'
$DraftDev = 'experiments\questions\question-drafts-v1.jsonl'
$Combined = "$QRun\run-d-training-only.jsonl"
& $Python -c 'from pathlib import Path; import sys; lf = bytes((10,)); sources = [Path(p).read_bytes().strip() for p in sys.argv[2:]]; Path(sys.argv[1]).write_bytes(lf.join(filter(None, sources)) + lf)' `
    "$Combined" "$Generated" "$DraftTrain"
if ($LASTEXITCODE -ne 0) { throw 'Failed to combine training pairs' }
& $Python -m experiments.finetune_ict "$Lab\core" 'tests\fixtures\core_benchmark' "$QRun\run-d" `
    --device cuda --epochs 2 --seed 13 --holdout-fraction 0.1 `
    --question-pairs "$Combined" --question-repeat 1 --exclude-cases "$DraftDev"
if ($LASTEXITCODE -ne 0) { throw 'Run D failed' }
```

Bring back the benchmark JSON, pilot and full generation and ranking metadata,
the kept JSONL, and `run-d/report.json`. Report ICT probe and AI-written dev-set
counts before and after, including `dev_summary_by_journey`, plus training loss
and peak GPU GiB. Training and development questions are AI-written and unreviewed.
These runs measure setup and speed. Keep all lab files under `$Lab` so that the
cleanup below also removes the GGUF, CUDA packages, and checkpoints.

From the generation window, set `$Bundle` to your USB kit path and copy the
question run before leaving.

```powershell
$Bundle = 'PASTE_USB_KIT_PATH'
Copy-Item -Recurse "$QRun" "$Bundle"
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

```bash
cp -R "$run" "$bundle/"
cd "$HOME"
rm -rI -- "$lab"
```
