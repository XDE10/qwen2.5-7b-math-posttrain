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

BENCH_DIR_OVERRIDE=""
EVALS_ROOT_OVERRIDE=""
BENCHMARKS_OVERRIDE=""
EXTRA_ARGS=("$@")
i=0
while [[ $i -lt ${#EXTRA_ARGS[@]} ]]; do
  arg="${EXTRA_ARGS[$i]}"
  case "$arg" in
    --bench-dir)
      [[ -n "$BENCH_DIR_OVERRIDE" ]] && { echo "Error: duplicate --bench-dir" >&2; exit 2; }
      i=$((i + 1))
      [[ $i -ge ${#EXTRA_ARGS[@]} ]] && { echo "Error: --bench-dir requires a value" >&2; exit 2; }
      BENCH_DIR_OVERRIDE="${EXTRA_ARGS[$i]}"
      ;;
    --bench-dir=*)
      [[ -n "$BENCH_DIR_OVERRIDE" ]] && { echo "Error: duplicate --bench-dir" >&2; exit 2; }
      BENCH_DIR_OVERRIDE="${arg#--bench-dir=}"
      ;;
    --evals-root)
      [[ -n "$EVALS_ROOT_OVERRIDE" ]] && { echo "Error: duplicate --evals-root" >&2; exit 2; }
      i=$((i + 1))
      [[ $i -ge ${#EXTRA_ARGS[@]} ]] && { echo "Error: --evals-root requires a value" >&2; exit 2; }
      EVALS_ROOT_OVERRIDE="${EXTRA_ARGS[$i]}"
      ;;
    --evals-root=*)
      [[ -n "$EVALS_ROOT_OVERRIDE" ]] && { echo "Error: duplicate --evals-root" >&2; exit 2; }
      EVALS_ROOT_OVERRIDE="${arg#--evals-root=}"
      ;;
    --benchmarks)
      [[ -n "$BENCHMARKS_OVERRIDE" ]] && { echo "Error: duplicate --benchmarks" >&2; exit 2; }
      i=$((i + 1))
      [[ $i -ge ${#EXTRA_ARGS[@]} ]] && { echo "Error: --benchmarks requires a value" >&2; exit 2; }
      BENCHMARKS_OVERRIDE="${EXTRA_ARGS[$i]}"
      ;;
    --benchmarks=*)
      [[ -n "$BENCHMARKS_OVERRIDE" ]] && { echo "Error: duplicate --benchmarks" >&2; exit 2; }
      BENCHMARKS_OVERRIDE="${arg#--benchmarks=}"
      ;;
    --engine|--tokenizer|--gpu-memory-utilization|--max-num-seqs|--attention-backend)
      i=$((i + 1))
      [[ $i -ge ${#EXTRA_ARGS[@]} ]] && { echo "Error: $arg requires a value" >&2; exit 2; }
      ;;
    --engine=*|--tokenizer=*|--gpu-memory-utilization=*|--max-num-seqs=*|--attention-backend=*)
      ;;
    *)
      echo "Error: unsupported or conflicting flag '$arg' in scripts/run_eval.sh (use full flag names or call generate/score directly)" >&2
      exit 2
      ;;
  esac
  i=$((i + 1))
done

BENCH_DIR="${BENCH_DIR_OVERRIDE:-${MATH_POSTTRAIN_DATA_DIR:-$REPO/data}/benchmarks}"
if [[ -n "$BENCHMARKS_OVERRIDE" ]]; then
  SCORE_BENCHMARKS="$BENCHMARKS_OVERRIDE"
else
  SCORE_BENCHMARKS="$("$PY" -c "import sys; from math_posttrain.common import load_config; from math_posttrain.generate import suite_spec; print(','.join(suite_spec(sys.argv[1], load_config('eval.json'))))" "$SUITE")"
fi
IFS=',' read -r -a NEEDED <<< "$SCORE_BENCHMARKS"

MISSING=0
for b in "${NEEDED[@]}"; do
  if [[ ! -f "$BENCH_DIR/$b.jsonl" ]]; then
    MISSING=1
    break
  fi
done
if [[ "$MISSING" -eq 1 ]]; then
  if [[ -n "$BENCH_DIR_OVERRIDE" ]]; then
    echo "Error: missing benchmark files under custom --bench-dir $BENCH_DIR" >&2
    exit 2
  fi
  echo "==> Benchmarks missing under $BENCH_DIR; downloading pinned benchmarks..."
  "$PY" -m math_posttrain.prepare_data --benchmarks
fi

echo "==> [1/2] Generating responses: model=$MODEL tag=$TAG suite=$SUITE benchmarks=$SCORE_BENCHMARKS"
"$PY" -m math_posttrain.generate --model "$MODEL" --tag "$TAG" --suite "$SUITE" "$@"

SCORE_ARGS=(--tags "$TAG" --benchmarks "$SCORE_BENCHMARKS" --require-gradable)
if [[ -n "$BENCH_DIR_OVERRIDE" ]]; then
  SCORE_ARGS+=(--bench-dir "$BENCH_DIR_OVERRIDE")
fi
if [[ -n "$EVALS_ROOT_OVERRIDE" ]]; then
  SCORE_ARGS+=(--evals-root "$EVALS_ROOT_OVERRIDE")
fi

echo "==> [2/2] Scoring responses with Math-Verify (--require-gradable)..."
"$PY" -m math_posttrain.score "${SCORE_ARGS[@]}"
