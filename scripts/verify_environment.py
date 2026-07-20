#!/usr/bin/env python3
"""Four-stage preflight for a local LongCat-Image-Edit checkpoint."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def fail(stage: str, error: Exception | str) -> None:
    print(json.dumps({"ok": False, "stage": stage, "error": str(error)}, ensure_ascii=False), file=sys.stderr)
    raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True, type=Path)
    parser.add_argument("--all-devices", action="store_true", help="Run BF16 matmul on every visible NPU")
    args = parser.parse_args()

    try:
        import torch
        import torch_npu  # noqa: F401: register the NPU backend
        from diffusers import LongCatImageEditPipeline
    except Exception as exc:
        fail("imports", exc)

    try:
        available = torch.npu.is_available()
        count = torch.npu.device_count() if available else 0
        if not available or count < 1:
            raise RuntimeError(f"NPU unavailable (device_count={count})")
        devices = range(count) if args.all_devices else range(1)
        for index in devices:
            device = torch.device(f"npu:{index}")
            torch.npu.set_device(device)
            left = torch.randn((128, 128), device=device, dtype=torch.bfloat16)
            right = torch.randn((128, 128), device=device, dtype=torch.bfloat16)
            result = left @ right
            torch.npu.synchronize(device)
            if result.device.type != "npu":
                raise RuntimeError(f"BF16 matmul did not stay on NPU {index}")
    except Exception as exc:
        fail("npu_bf16_matmul", exc)

    try:
        if not args.model_path.is_dir():
            raise FileNotFoundError(args.model_path)
        # Loading from local files proves both the checkpoint layout and pipeline class without network access.
        pipe = LongCatImageEditPipeline.from_pretrained(
            str(args.model_path), torch_dtype=torch.bfloat16, local_files_only=True
        )
        components = sorted(pipe.components.keys())
        del pipe
    except Exception as exc:
        fail("local_pipeline_load", exc)

    print(json.dumps({"ok": True, "npu_devices": count, "pipeline_components": components}, ensure_ascii=False))


if __name__ == "__main__":
    main()
