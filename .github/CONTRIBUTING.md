# Contributing · 贡献指南

Run the checks from the repository root in a CPU development environment. 在仓库根目录使用 CPU 开发环境运行以下检查。

```bash
python -m pip install -e ".[dev,data]" "math-verify[antlr4_13_2]==0.9.0"
math-posttrain doctor
math-posttrain verify-results
pytest -v
```

Run the evaluation entrypoint offline with synthetic benchmark rows. 以下命令用合成评测样本验证离线评测流程。

```bash
TMP_WS=$(mktemp -d) && mkdir -p "$TMP_WS/data/benchmarks"
printf '{"sample_id":"math500/00","problem":"2+2","answer":"4","level":1}\n' > "$TMP_WS/data/benchmarks/math500.jsonl"
printf '{"sample_id":"aime24/00","problem":"3*7","answer":"21"}\n' > "$TMP_WS/data/benchmarks/aime24.jsonl"
MATH_POSTTRAIN_DATA_DIR="$TMP_WS/data" MATH_POSTTRAIN_OUTPUT_DIR="$TMP_WS/outputs" \
  bash scripts/run_eval.sh base smoke_demo smoke --engine fake && rm -rf "$TMP_WS"

```

Keep public commands and both README sections in sync. Describe the change and its verification in the pull request. 公开命令变更时同步 README 的中英文说明，并在 PR 中写明改动和验证结果。
