#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    rows = [json.loads(path.read_text(encoding="utf-8")) for path in args.output_dir.rglob("*.json")]
    completed = [row for row in rows if row.get("ok")]
    elapsed = sum(row.get("elapsed_seconds", 0) for row in completed)
    print(json.dumps({
        "tasks": len(rows), "succeeded": len(completed), "failed": len(rows) - len(completed),
        "total_worker_seconds": round(elapsed, 3),
        "mean_seconds": round(elapsed / len(completed), 3) if completed else None,
        "max_host_rss_bytes": max((row.get("host_rss_bytes", 0) for row in rows), default=0),
        "max_npu_allocated_bytes": max((row.get("npu_max_allocated_bytes", 0) for row in rows), default=0),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
