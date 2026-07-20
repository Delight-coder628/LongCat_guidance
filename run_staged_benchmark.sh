#!/usr/bin/env bash
# Run 1 -> 2 -> 4 -> 8 independent single-NPU workers; no DDP or collectives.
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to the downloaded LongCat-Image-Edit directory}"
MANIFEST="${MANIFEST:-$PROJECT_DIR/tasks/edit_tasks.jsonl}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$PROJECT_DIR/output}"
NPU_DEVICES="${NPU_DEVICES:-0,1,2,3,4,5,6,7}"
STAGES="${STAGES:-1 2 4 8}"

IFS=',' read -r -a devices <<< "$NPU_DEVICES"
source "${CANN_HOME:-/usr/local/Ascend/ascend-toolkit/latest}/set_env.sh"
python "$PROJECT_DIR/scripts/verify_environment.py" --model-path "$MODEL_PATH" --all-devices

for workers in $STAGES; do
  (( ${#devices[@]} >= workers )) || { echo "Need $workers devices; NPU_DEVICES=$NPU_DEVICES" >&2; exit 2; }
  stage_dir="$OUTPUT_ROOT/${workers}workers"
  mkdir -p "$stage_dir"
  echo "=== starting $workers independent workers ==="
  pids=()
  for ((slot=0; slot<workers; slot++)); do
    physical="${devices[$slot]}"
    log="$stage_dir/worker-${slot}.log"
    ASCEND_RT_VISIBLE_DEVICES="$physical" PHYSICAL_NPU="$physical" LOCAL_RANK=0 WORKER_INDEX="$slot" WORKER_COUNT="$workers" \
      python "$PROJECT_DIR/scripts/edit_worker.py" --model-path "$MODEL_PATH" --manifest "$MANIFEST" --output-dir "$stage_dir" \
      --worker-index "$slot" --worker-count "$workers" --physical-device "$physical" >"$log" 2>&1 &
    pids+=("$!")
    sleep 3  # avoid all eight processes simultaneously allocating host RAM and compiling kernels
  done
  failed=0
  for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
  python "$PROJECT_DIR/scripts/summarize_results.py" "$stage_dir" | tee "$stage_dir/summary.json"
  (( failed == 0 )) || { echo "$workers-worker stage failed; inspect $stage_dir/*.log and JSON metadata" >&2; exit 1; }
done
