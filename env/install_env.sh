#!/usr/bin/env bash
# Create a clean LongCat inference environment. Run on the Ascend Linux server.
set -euo pipefail

ENV_NAME="${ENV_NAME:-longcat-edit-npu}"
CANN_HOME="${CANN_HOME:-/usr/local/Ascend/ascend-toolkit/latest}"
WHEEL_DIR="${WHEEL_DIR:?Set WHEEL_DIR to the directory containing the official torch and torch_npu wheels}"
TORCH_WHEEL="${TORCH_WHEEL:?Set TORCH_WHEEL to the exact torch 2.4.0 wheel filename in WHEEL_DIR}"
TORCH_NPU_WHEEL="${TORCH_NPU_WHEEL:?Set TORCH_NPU_WHEEL to the exact torch_npu 2.4.0.post2 wheel filename in WHEEL_DIR}"
TORCHVISION_WHEEL="${TORCHVISION_WHEEL:?Set TORCHVISION_WHEEL to the exact torchvision 0.19.0 wheel filename in WHEEL_DIR}"
OFFLINE_WHEEL_DIR="${OFFLINE_WHEEL_DIR:-}"

test -f "$CANN_HOME/set_env.sh" || { echo "CANN set_env.sh not found: $CANN_HOME/set_env.sh" >&2; exit 2; }
test -f "$WHEEL_DIR/$TORCH_WHEEL" || { echo "Missing $WHEEL_DIR/$TORCH_WHEEL" >&2; exit 2; }
test -f "$WHEEL_DIR/$TORCH_NPU_WHEEL" || { echo "Missing $WHEEL_DIR/$TORCH_NPU_WHEEL" >&2; exit 2; }
test -f "$WHEEL_DIR/$TORCHVISION_WHEEL" || { echo "Missing $WHEEL_DIR/$TORCHVISION_WHEEL" >&2; exit 2; }
if [[ -n "$OFFLINE_WHEEL_DIR" ]]; then
  test -d "$OFFLINE_WHEEL_DIR" || { echo "OFFLINE_WHEEL_DIR does not exist: $OFFLINE_WHEEL_DIR" >&2; exit 2; }
  PIP_SOURCE=(--no-index --find-links "$OFFLINE_WHEEL_DIR")
else
  PIP_SOURCE=()
fi

source "$CANN_HOME/set_env.sh"
conda create -y -n "$ENV_NAME" python=3.10 pip
eval "$(conda shell.bash hook)"
conda activate "$ENV_NAME"
if [[ -z "$OFFLINE_WHEEL_DIR" ]]; then
  python -m pip install --upgrade "pip<25" setuptools wheel
fi

# These two wheels must be the matched official CANN 8.0.0 / Python 3.10 / CPU-architecture pair.
python -m pip install --no-deps "$WHEEL_DIR/$TORCH_WHEEL" "$WHEEL_DIR/$TORCH_NPU_WHEEL"
python -m pip install --no-deps "$WHEEL_DIR/$TORCHVISION_WHEEL"
python -m pip install "${PIP_SOURCE[@]}" -r "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/requirements-app.txt"
python -m pip check
python -c "import torch, torch_npu; print('torch=', torch.__version__, 'torch_npu=', torch_npu.__version__, 'npu=', torch.npu.is_available())"
