# LongCat-Image-Edit · Ascend 910B 8-NPU validation kit

This directory is self-contained and is intended to be copied to the Linux Ascend server. It intentionally does **not** use the upstream LongCat training requirements, DeepSpeed, `torchrun`, DDP, model sharding, or CPU offload.

For the recommended Chinese, pip-first operating procedure and the handoff instructions for an internal agent, see [RUNBOOK_CN.md](RUNBOOK_CN.md).

## Before installing

1. Have the administrator confirm that the installed driver/firmware supports CANN 8.0.0. Install CANN and use its `set_env.sh`.
2. Obtain the two exact official CANN 8.0.0, Python 3.10, host-architecture matched wheels: `torch 2.4.0` and `torch_npu 2.4.0.post2`. Obtain `torchvision 0.19.0` too, preferably as its matching wheel.
3. Put the complete `LongCat-Image-Edit` model directory on local disk and put a test image at `assets/source.png`. The provided eight tasks deliberately share that image so the first run needs only one input image.

`tasks/chinese_prompt_examples.json` contains ready-to-copy Chinese prompts. When replacing a task prompt with the text example, retain its Chinese quotation marks around the target text; this is required for LongCat text rendering.

## Create the clean environment

```bash
cd longcat_ascend_8npu
export WHEEL_DIR=/data/wheels
export TORCH_WHEEL=torch-2.4.0+cpu-cp310-cp310-linux_x86_64.whl
export TORCH_NPU_WHEEL=torch_npu-2.4.0.post2-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
export TORCHVISION_WHEEL=torchvision-0.19.0-cp310-cp310-linux_x86_64.whl
bash env/install_env.sh
conda activate longcat-edit-npu
```

The filenames above are examples only: use the files that match the server CPU (`x86_64` or `aarch64`) and official CANN package. The script refuses to guess them.

## Fully offline installation

Do not download Linux packages from Windows Python: those wheels are usually Windows builds. On an Internet-connected Linux machine with the **same CPU architecture** as the server and Python 3.10, copy this toolkit and run:

```bash
mkdir -p offline-wheels
python3.10 -m pip download --only-binary=:all: --dest offline-wheels -r requirements-app.txt \
  'torch==2.4.0' 'torchvision==0.19.0'
```

This downloads the pinned application packages **and all transitive dependencies**, including Hugging Face packages. Separately place the three architecture-matched official Ascend wheels (`torch 2.4.0`, `torch_npu 2.4.0.post2`, `torchvision 0.19.0`) in `offline-wheels`. Transfer this one directory to the server by the approved internal method. Then install without any package-index access:

```bash
export WHEEL_DIR=/data/offline-wheels
export OFFLINE_WHEEL_DIR=/data/offline-wheels
export TORCH_WHEEL=torch-2.4.0+cpu-cp310-cp310-linux_x86_64.whl
export TORCH_NPU_WHEEL=torch_npu-2.4.0.post2-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
export TORCHVISION_WHEEL=torchvision-0.19.0-cp310-cp310-linux_x86_64.whl
bash env/install_env.sh
```

Replace the example filenames with the actual downloaded names. `OFFLINE_WHEEL_DIR` makes the script use `--no-index --find-links`; a missing dependency therefore fails immediately instead of silently using the Internet.

## Preflight and benchmark

```bash
export MODEL_PATH=/data/models/LongCat-Image-Edit
python scripts/verify_environment.py --model-path "$MODEL_PATH" --all-devices
bash run_staged_benchmark.sh
```

The launcher runs 1, then 2, then 4, then 8 workers. Each worker receives exactly one visible NPU and loads a complete BF16 pipeline on that card. It starts workers three seconds apart to reduce host-memory and compile spikes. It stops after a failed stage; inspect `output/<N>workers/worker-*.log` and the per-image JSON metadata.

For a repeatability test, run one stage twice:

```bash
STAGES=1 OUTPUT_ROOT=output/repeat-a bash run_staged_benchmark.sh
STAGES=1 OUTPUT_ROOT=output/repeat-b bash run_staged_benchmark.sh
```

Compare PNGs for the same task and seed. NPU operator nondeterminism can cause small pixel differences; the JSON files preserve all run parameters and package versions.

## Results

An image is written as `output/<worker-count>workers/<task-id>/<seed>.png`. Its JSON sibling includes prompt, seed, worker/NPU assignment, package versions, elapsed time, RSS, maximum allocated NPU memory, and `npu-smi info`. `summary.json` aggregates success count, mean worker time, and observed memory maxima.

The initial settings are deliberately fixed to official standard-Edit values: BF16, 50 inference steps, CFG 4.5, and one image per prompt. Text tasks use quoted target text, which is required by the model's character-level text handling.
