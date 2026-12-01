#!/usr/bin/env bash
# One-click single-GPU full-parameter QFFT / SFT training (auto-prepares decontaminated s1K-1.1 data).
# Usage:
#   bash scripts/run_train_qfft.sh [config=train/qfft_r1.json] [extra train_sft args...]
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

if [[ $# -ge 1 && "${1}" != -* ]]; then
  CONFIG="$1"
  shift
else
  CONFIG="train/qfft_r1.json"
fi

if [[ -n "${PYTHON:-}" ]]; then
  PY="$PYTHON"
elif command -v python3 >/dev/null 2>&1 && python3 -c "import sys" >/dev/null 2>&1; then
  PY="python3"
elif command -v python >/dev/null 2>&1 && python -c "import sys" >/dev/null 2>&1; then
  PY="python"
else
  echo "Error: Python 3 interpreter not found. Set PYTHON=/path/to/python." >&2
  exit 1
fi
case "$(uname -s 2>/dev/null || echo '')" in
  MINGW*|MSYS*|CYGWIN*)
    SRC_DIR="$(cygpath -w "$REPO/src" 2>/dev/null || echo "$REPO/src")"
    export PYTHONPATH="$SRC_DIR${PYTHONPATH:+;$PYTHONPATH}"
    ;;
  *)
    export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"
    ;;
esac
export PYTHONUTF8=1

SKIP_PREP=0
for arg in "$@"; do
  case "$arg" in
    -h|--help|--resume|--data|--data=*) SKIP_PREP=1 ;;
  esac
done

if [[ "$SKIP_PREP" -eq 0 ]]; then
  CFG_DATA="$("$PY" -c "import sys; from math_posttrain.common import load_config; print(load_config(sys.argv[1]).get('data', 'train/r1_qfft.jsonl'))" "$CONFIG" 2>/dev/null || echo "train/r1_qfft.jsonl")"
  DATA_FILE="${MATH_POSTTRAIN_DATA_DIR:-$REPO/data}/$CFG_DATA"
  if [[ "$CFG_DATA" == "train/r1_qfft.jsonl" && ! -f "$DATA_FILE" ]]; then
    echo "==> Preparing decontaminated R1 QFFT dataset from public Hugging Face sources..."
    "$PY" -m math_posttrain.prepare_data --sft
  fi
fi

echo "==> Launching single-GPU training: config=$CONFIG"
"$PY" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=1 \
  -m math_posttrain.train_sft --config "$CONFIG" "$@"
