#!/usr/bin/env bash
# One-click single-GPU LoRA-GRPO / MMR-DR-GRPO training (auto-prepares decontaminated OpenR1 prompt pool).
# Usage:
#   bash scripts/run_train_grpo.sh [config=grpo/mmr_dr50.json] [extra grpo args...]
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

if [[ $# -ge 1 && "${1}" != -* ]]; then
  CONFIG="$1"
  shift
else
  CONFIG="grpo/mmr_dr50.json"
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
    -h|--help|--resume|--pool|--pool=*) SKIP_PREP=1 ;;
  esac
done

if [[ "$SKIP_PREP" -eq 0 ]]; then
  CFG_POOL="$("$PY" -c "import sys; from math_posttrain.common import load_config; print(load_config(sys.argv[1]).get('pool_file', 'train/rl_pool.jsonl'))" "$CONFIG" 2>/dev/null || echo "train/rl_pool.jsonl")"
  POOL_FILE="${MATH_POSTTRAIN_DATA_DIR:-$REPO/data}/$CFG_POOL"
  if [[ "$CFG_POOL" == "train/rl_pool.jsonl" && ! -f "$POOL_FILE" ]]; then
    echo "==> Preparing decontaminated OpenR1 RL prompt pool from Hugging Face..."
    "$PY" -m math_posttrain.prepare_data --rl
  fi
fi

echo "==> Launching single-GPU LoRA-GRPO training: config=$CONFIG"
"$PY" -m math_posttrain.grpo --config "$CONFIG" "$@"
