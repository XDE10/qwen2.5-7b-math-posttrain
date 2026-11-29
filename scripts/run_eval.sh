#!/usr/bin/env bash
# One-click evaluation: auto-fetch pinned benchmarks -> vLLM 32K generation -> Math-Verify scoring.
# Usage:
#   bash scripts/run_eval.sh [model=qfft_r1] [tag=qfft_r1] [suite=full] [extra generate args...]
# Examples:
#   bash scripts/run_eval.sh qfft_r1 qfft_r1 full
#   bash scripts/run_eval.sh XDE10/Qwen2.5-7B-Math-QFFT-R1 qfft_r1 competition
#   bash scripts/run_eval.sh base smoke_demo smoke --engine fake
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

MODEL="${1:-qfft_r1}"
if [[ $# -ge 2 && -n "${2:-}" ]]; then
  TAG="$2"
else
  TAG="${MODEL#run:}"
  TAG="${TAG//\\//}"
  TAG="${TAG#/}"
  TAG="${TAG%/}"
  TAG="${TAG//\//_}"
fi
SUITE="${3:-full}"
shift $(( $# >= 3 ? 3 : $# ))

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
export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUTF8=1

BENCH_DIR="${MATH_POSTTRAIN_DATA_DIR:-$REPO/data}/benchmarks"
case "$SUITE" in
  full)        NEEDED=(math500 aime24 aime25 amc23 gsm8k) ;;
  competition) NEEDED=(aime24 aime25 amc23) ;;
  quick)       NEEDED=(math500 aime24 aime25 amc23) ;;
  smoke)       NEEDED=(math500 aime24) ;;
  *)           NEEDED=(math500) ;;
esac
MISSING=0
for b in "${NEEDED[@]}"; do
  if [[ ! -f "$BENCH_DIR/$b.jsonl" ]]; then
    MISSING=1
    break
  fi
done
if [[ "$MISSING" -eq 1 ]]; then
  echo "==> Benchmarks missing under $BENCH_DIR; downloading pinned benchmarks..."
  "$PY" -m math_posttrain.prepare_data --benchmarks
fi

echo "==> [1/2] Generating responses: model=$MODEL tag=$TAG suite=$SUITE"
"$PY" -m math_posttrain.generate --model "$MODEL" --tag "$TAG" --suite "$SUITE" "$@"

echo "==> [2/2] Scoring responses with Math-Verify..."
"$PY" -m math_posttrain.score --tags "$TAG"
