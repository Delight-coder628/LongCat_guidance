#!/usr/bin/env python3
"""One independent LongCat edit worker. It deliberately does not initialize DDP."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
import traceback
from importlib.metadata import version
from pathlib import Path

import psutil
import torch
import torch_npu  # noqa: F401: register NPU backend before loading Diffusers
from PIL import Image
from diffusers import LongCatImageEditPipeline


def atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def npu_smi() -> str | None:
    try:
        return subprocess.check_output(["npu-smi", "info"], text=True, stderr=subprocess.STDOUT, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return None


def load_tasks(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--worker-index", type=int, default=int(os.environ.get("WORKER_INDEX", os.environ.get("RANK", "0"))))
    parser.add_argument("--worker-count", type=int, default=int(os.environ.get("WORKER_COUNT", os.environ.get("WORLD_SIZE", "1"))))
    parser.add_argument("--physical-device", default=os.environ.get("PHYSICAL_NPU", "unknown"))
    args = parser.parse_args()
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device(f"npu:{local_rank}")
    torch.npu.set_device(device)
    tasks = [task for index, task in enumerate(load_tasks(args.manifest)) if index % args.worker_count == args.worker_index]
    if not tasks:
        print(f"worker {args.worker_index}: no tasks")
        return

    pipe = LongCatImageEditPipeline.from_pretrained(
        str(args.model_path), torch_dtype=torch.bfloat16, local_files_only=True
    )
    # With a 32 GB 910B this is the intended fast path; do not enable CPU offload in the 8-worker run.
    pipe.to(device)
    process = psutil.Process()
    for task in tasks:
        task_id, seed = task["task_id"], int(task["seed"])
        output = args.output_dir / task_id / f"{seed}.png"
        output.parent.mkdir(parents=True, exist_ok=True)
        metadata_path = output.with_suffix(".json")
        metadata = {
            "task": task, "worker_index": args.worker_index, "worker_count": args.worker_count,
            "local_rank": local_rank, "physical_device": args.physical_device, "device": str(device),
            "versions": {name: version(name) for name in ("torch", "torch-npu", "diffusers", "transformers", "accelerate", "numpy")},
        }
        started = time.perf_counter()
        try:
            source = Path(task["input_image"])
            if not source.is_file():
                raise FileNotFoundError(f"input_image not found: {source}")
            image = Image.open(source).convert("RGB")
            result = pipe(
                image, task["prompt"], negative_prompt=task.get("negative_prompt", ""),
                guidance_scale=float(task.get("guidance_scale", 4.5)),
                num_inference_steps=int(task.get("num_inference_steps", 50)), num_images_per_prompt=1,
                generator=torch.Generator("cpu").manual_seed(seed),
            ).images[0]
            torch.npu.synchronize(device)
            temporary_image = output.with_name(output.stem + ".tmp.png")
            result.save(temporary_image)
            temporary_image.replace(output)
            metadata.update({"ok": True, "output": str(output), "elapsed_seconds": round(time.perf_counter() - started, 3)})
        except Exception as exc:
            metadata.update({"ok": False, "error": repr(exc), "traceback": traceback.format_exc(), "elapsed_seconds": round(time.perf_counter() - started, 3)})
        metadata["host_rss_bytes"] = process.memory_info().rss
        metadata["npu_max_allocated_bytes"] = int(torch.npu.max_memory_allocated(device))
        metadata["npu_smi_info"] = npu_smi()
        atomic_json(metadata_path, metadata)
        print(json.dumps({"task_id": task_id, "ok": metadata["ok"], "metadata": str(metadata_path)}, ensure_ascii=False), flush=True)
        if not metadata["ok"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
