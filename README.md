**English** | [简体中文](README.zh-CN.md)

# Qwen2.5-7B-Instruct Math Reasoning Post-Training (QFFT / SFT + LoRA-GRPO)

Minimalist, zero-hardcoding single-GPU mathematical reasoning post-training pipeline and empirical study for `Qwen2.5-7B-Instruct`, covering **decontaminated public dataset preparation, single-GPU full-parameter QFFT/SFT (DeepSpeed ZeRO-2 CPU Offload + Liger), single-GPU LoRA-GRPO / MMR-DR-GRPO (TRL + colocated vLLM), unified 32K evaluation, and per-problem paired bootstrap testing**.

> **For AI coding & deployment agents**: read [`AGENTS.md`](AGENTS.md) first for environment setup matrices, verification commands, deployment playbooks, and repository guardrails.

---

## Published Models (Hugging Face)

Trained weights are hosted on Hugging Face Hub and load directly via `transformers`, `peft`, `vLLM`, or the `math-posttrain` CLI:

| Model | Hugging Face Repository | Format / Size | Comp100 (`mean@n`) | Highlights |
|---|---|---|---:|---|
| **`R1 QFFT-750` (Primary)** | [`XDE10/Qwen2.5-7B-Math-QFFT-R1`](https://huggingface.co/XDE10/Qwen2.5-7B-Math-QFFT-R1) | Full bf16 (14.18 GiB) | **33.63%** | `+7.56 pp` `[+3.88, +11.44]` vs base (`rev: 2afcc63`) |
| **`MMR-50` LoRA Adapter** | [`XDE10/Qwen2.5-7B-Math-QFFT-R1-MMR50-LoRA`](https://huggingface.co/XDE10/Qwen2.5-7B-Math-QFFT-R1-MMR50-LoRA) | LoRA Adapter (616 MiB) | **34.50%** | Best balanced 5/5 RL checkpoint on `qfft_r1` (`rev: ec6c8a5`) |

---

## Key Benchmark Results (Unified 32K Native RoPE, `mean@n`, Tier-A Recomputable)

All models share identical prompt tokens, native 32K RoPE (no YaRN; `qwen_math` uses native 4K), `temperature=0.6`, `top_p=0.95`, deterministic per-(problem, draw) seeds, and `Math-Verify 0.9.0` grading (final segment after the last `<|im_start|>answer` or, if absent, `</think>`, falling back to full text for plain Instruct models; last `\boxed{}` first, comma-joined distinct boxes for multi-answer questions, and Math-Verify tail fallback when unboxed; no LLM judge; **4,599 generations per complete 5-benchmark model**: AIME24 ×16, AIME25 ×16, AMC23 ×8, MATH-500 ×4, GSM8K ×1; `grader_failure_rate = 0.0` across all 8 primary models). Every formal score and paired bootstrap CI below is **Tier-A recomputable on CPU** from [`results/per_problem_ledger.json`](results/per_problem_ledger.json) via `math-posttrain verify-results`:

| Model | AIME24 (×16) | AIME25 (×16) | AMC23 (×8) | **Comp100** | MATH-500 (×4) | GSM8K (×1) | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| `Qwen/Qwen2.5-7B-Instruct` (`base`) | 11.25% | 7.71% | 50.94% | **26.06%** | 76.80% | 91.58% | Pinned rev `a09a354` (Tier-A) |
| `lwl-uestc/QFFT-S1-7B` (`qfft_official`) | 20.83% | 16.04% | 61.25% | **35.56%** | 81.10% | 92.27% | Same protocol (Tier-A) |
| `PJiNH/QFFT-repro-S1.1-SFT-7B` (`sft_repro`) | 18.75% | 16.88% | 61.25% | **35.19%** | 81.70% | 92.34% | Accuracy Tier-A; length ~2× / GSM8K 2,191 tok (Tier-B) |
| `Qwen/Qwen2.5-Math-7B-Instruct` (`qwen_math`, 4K) | 12.29% | 11.46% | 55.63% | **29.38%** | 83.40% | 95.30% | Native 4K math reference (Tier-A) |
| **`R1 QFFT-750` (Primary)** | **18.54%** | **14.79%** | **59.06%** | **33.63%** | **80.50%** | **91.43%** | **`+7.56 pp` `[+3.88, +11.44]` vs base (Tier-A)** |
| **`R1 + MMR-DR-GRPO 50 steps`** | **18.75%** | **16.25%** | **60.00%** | **34.50%** | **80.35%** | **92.42%** | `+0.88 pp` `[−1.38, +3.31]` vs QFFT (Tier-A) |

### Key Takeaways
- **Statistically significant QFFT gain with concise easy-problem reasoning**: Full-parameter QFFT on the historical 1,000-row decontaminated DeepSeek-R1 set lifts Comp100 by **`+7.56 pp` (`[+3.88, +11.44]`, `p < 0.001`, Tier-A)** and MATH-500 from `76.80% → 80.50%` (Tier-A). Relative to the public `qfft_official` anchor, the paired gap is `−1.94 pp` (`95% CI [−4.06, +0.06]`, spanning zero, Tier-A; equivalence is not formally claimed). In archived length/stratification summaries (Tier-B), `R1 QFFT-750` stays concise on easy problems while allocating long chains to harder items (GSM8K `476` tok vs SFT `2,191` tok; MATH-500 Level 1 `521` tok / `7.6%` reflection vs Level 5 `6,374` tok / `50.7%` reflection).
- **Honest RL findings & mechanistic diagnostics**:
  - `MMR-50` (50 steps inside its 500-step schedule's 50-step warmup ramp) is the most balanced complete 5-benchmark RL checkpoint (`34.50%` Comp100, `92.42%` GSM8K, Tier-A; archived AIME24/25 `maj@16` `+6.7 / +10.0 pp`, Tier-B), though its paired 95% CI vs QFFT crosses zero (`[−1.38, +3.31]`, Tier-A);
  - Switching colocated vLLM importance sampling from `sequence_mask` to `token_mask` on a 59-problem 2026 competition holdout (Tier-B historical archive) yields an accuracy difference of `+0.21 pp` (`95% CI [−2.54, +2.97]`, permitting small degradation) alongside a **−16.8% point-estimate length reduction (`−1,743.5` tokens, `95% CI [−2,681.6, −841.9]` tokens)**;
  - Telemetry and offline replay across the 311-step MMR extension (Tier-B historical archive) support mechanistic diagnoses for why RL stalled (KL pinned at `0.0022–0.0031` under 16K `dr_grpo` denominator + `1e-6` LoRA LR + `beta=0.04`, plus composite reward inversion giving negative advantages to 145/181 correct draws in all-correct groups), with single-variable causal ablations left for future work.

> **Published Checkpoints vs. Clean Public Recipes**: See [`results/provenance.json`](results/provenance.json). The published Hugging Face weights (`qfft_r1`, `mmr50_lora`) were trained on historical frozen v93 inputs (1,000-row replaced s1K-1.1 with registered `data_sha256: 047df3c8...`; 400-row approved OpenR1 draw `52914cf8...` at commit `85f98e3`). For clone-and-run cleanliness, the default public scripts build **996** drop-only decontaminated s1K-1.1 rows and a deterministic pinned-revision OpenR1 RL pool (`bd025079093a`), and `configs/grpo/dapo_16k.json` is an updated `token_mask` example distinct from the historical 30-step `sequence_mask` pilot.

See [`results/eval_summary.md`](results/eval_summary.md), [`results/provenance.json`](results/provenance.json), and [`docs/experiment_report.md`](docs/experiment_report.md) (in Chinese) for full tables, provenance, and technical analysis.

---

## Quick Start (Clone & Run)

> - All paths are configurable via environment variables (defaulting to `./data/` and `./outputs/`), with zero hardcoded local paths or cloud-specific coupling. Set `HF_ENDPOINT` if using a Hugging Face mirror.
> - Use **separate virtual environments** for `eval`, `train`, and `rl` stages because `vllm`, `trl`, and `deepspeed` pin mutually incompatible `vllm`/`transformers` versions. **Platform & Python matrix**: CPU dev/tests/ledger verification support Python `>= 3.10` on Linux/macOS/Windows; GPU `eval` (`vllm==0.33.0`) and `rl` (`vllm==0.32.0`) require **Linux + Python 3.11–3.12**.

### 1. Install & Self-Check (No GPU Required)

```bash
git clone https://github.com/XDE10/qwen2.5-7b-math-posttrain.git
cd qwen2.5-7b-math-posttrain

pip install -e ".[dev,data]" "math-verify[antlr4_13_2]==0.9.0"
math-posttrain doctor
math-posttrain verify-results
pytest -q
```

### 2. One-Click Inference Demo (Transformers, Published Hugging Face Weights)

> This CLI is a quick Transformers demo (default `--max-new-tokens 4096`, `skip_special_tokens=True`), distinct from the formal 32K native-RoPE vLLM evaluation protocol (where AIME24 `R1 QFFT-750` averages `14,651` tokens).

```bash
pip install -e ".[infer]"

# Primary R1 QFFT-750 checkpoint
math-posttrain infer --prompt "Find all real values of x such that x^2 - 5x + 6 = 0."

# With companion MMR-50 LoRA adapter (base-adapter compatibility is verified automatically)
math-posttrain infer --adapter mmr50_lora --prompt "Find the remainder when 2^100 is divided by 7."
```

For a local base, the adapter must carry a matching model fingerprint or a verifiable Hugging Face base identity. Use `--allow-base-mismatch` only when you have independently checked the pair. The same check applies to `merge-lora`.

### 3. One-Click Evaluation (Auto-Fetch Benchmarks + vLLM 32K + Math-Verify)

```bash
pip install -r requirements/eval.txt && pip install -e . --no-deps

# Evaluate published checkpoint (accepts registry alias, or any Qwen2.5-tokenizer-compatible HF repo ID / local path)
bash scripts/run_eval.sh qfft_r1 qfft_r1 full

# Zero-GPU offline end-to-end smoke check in a temp workspace (requires math-verify from eval env):
TMP_WS=$(mktemp -d) && mkdir -p "$TMP_WS/data/benchmarks"
printf '{"sample_id":"math500/00","problem":"2+2","answer":"4","level":1}\n' > "$TMP_WS/data/benchmarks/math500.jsonl"
printf '{"sample_id":"aime24/00","problem":"3*7","answer":"21"}\n' > "$TMP_WS/data/benchmarks/aime24.jsonl"
MATH_POSTTRAIN_DATA_DIR="$TMP_WS/data" MATH_POSTTRAIN_OUTPUT_DIR="$TMP_WS/outputs" \
  bash scripts/run_eval.sh base smoke_demo smoke --engine fake && rm -rf "$TMP_WS"

# Paired per-problem bootstrap comparison between two evaluated tags:
math-posttrain score --tags qfft_r1,base --compare qfft_r1:base --per-problem
```

All evaluated prompts are checked against the target tokenizer. vLLM generation records its execution settings, including the requested attention backend. Use a new tag when those settings change or when continuing a vLLM run whose saved identity predates these fields. Scoring reports unresolved verifier failures in `score_failure.json` and stops before computing accuracy. The one-click wrapper also checks draw coverage.

### 4. One-Click Single-GPU Training (Auto-Fetch & 13-Gram Decontaminate Data)

```bash
# 4a. Full-parameter QFFT (keep CUDA-matched PyTorch installed; >=80 GB VRAM + >=128 GB RAM)
pip install -r requirements/train.txt && pip install -e . --no-deps
bash scripts/run_train_qfft.sh                       # default: configs/train/qfft_r1.json

# 4b. LoRA-GRPO / MMR-DR-GRPO (initializes from published Hugging Face qfft_r1 by default)
pip install -r requirements/rl.txt && pip install -e . --no-deps
bash scripts/run_train_grpo.sh                       # default: configs/grpo/mmr_dr50.json
bash scripts/run_train_grpo.sh grpo/dapo_16k.json    # or DAPO-GRPO config
```

Data preparation verifies cached benchmark checksums before decontamination. Rebuild a damaged cache with `math-posttrain prepare-data --benchmarks`. Start each new training run in an empty output directory. For `--resume`, keep the model, tokenizer, data and effective training settings, including `--max-steps`, the same. Each completed checkpoint records its run ID and saved files. For an older checkpoint without this record, check its provenance before adding `--allow-legacy-resume`.

---

## GPU Smoke Test

On 2026-11-30, the manual GPU check passed on one NVIDIA L4 using commit `1717a2e`, a one-layer Qwen2 fixture with 9.77M parameters, and the pinned Qwen2.5 tokenizer.

- **QFFT checkpoint resume.** DeepSpeed ZeRO-2 with CPU offload and Liger saved at step 1 and resumed to step 2. Final weights matched the uninterrupted control exactly. Changing `--max-steps` was rejected.
- **LoRA merge.** A one-step CUDA adapter was merged and reloaded. Merged BF16 logits differed from the attached-adapter logits by at most `0.00390625`, with `use_cache=True` after reload.
- **vLLM evaluation.** vLLM 0.33.0 used `FLASH_ATTN` for two draws on one question. Resuming retained the first draw and reproduced the missing one. A backend change was rejected, and Math-Verify scored both draws as `no_answer`.

The same small-model checks passed on a Colab G4 (NVIDIA RTX PRO 6000 Blackwell Server Edition) at `f45891a`. The final QFFT weights again matched the uninterrupted control exactly, the LoRA merge had the same maximum logit difference, and vLLM passed generation, draw recovery, and Math-Verify scoring with `TRITON_ATTN`.

This check covered the small-fixture execution paths. Full-size 7B training and resume, the published 7B weight and adapter pair, the supervised SFT and GRPO/MMR training paths, and formal 32K benchmark accuracy remain outside its scope. [Experiment report](docs/experiment_report.md#42-gpu-实机验收)

## Repository Structure

```text
qwen2.5-7b-math-posttrain/
├── .github/workflows/ci.yml       # CPU CI workflow (`doctor`, `pytest`, offline fake eval check)
├── AGENTS.md                      # Machine-readable guide for AI coding & deployment agents
├── LICENSE                        # Apache License 2.0
├── README.md                      # English documentation
├── README.zh-CN.md                # Simplified Chinese documentation
├── pyproject.toml                 # Packaging metadata, optional extras, `math-posttrain` CLI
├── configs/
│   ├── eval.json                  # Pinned HF model registry & unified 32K evaluation suites
│   ├── deepspeed_zero2.json       # Single-GPU 7B ZeRO-2 CPU Offload config
│   ├── decontam_review.json       # Reviewed 13-gram decontamination decisions for s1K-1.1
│   ├── train/                     # Full-parameter QFFT / SFT configs (`qfft_r1.json`, `sft_r1.json`)
│   └── grpo/                      # LoRA-GRPO configs (`mmr_dr50.json`, `dapo_16k.json`)
├── requirements/                  # Stage-isolated dependency files (`train.txt`, `eval.txt`, `rl.txt`)
├── scripts/                       # One-click evaluation & training entrypoints
├── src/math_posttrain/            # Core Python package
├── results/
│   ├── eval_summary.md            # Complete benchmark results, paired CIs, and length stats
│   ├── per_problem_ledger.json    # Compact Tier-A per-problem counts (<100 KB, zero raw text)
│   └── provenance.json            # Dual-track checkpoint provenance & Tier A/B auditability index
├── docs/experiment_report.md      # Technical report & RL failure-mode post-mortem
└── tests/                         # Fast unit & zero-GPU end-to-end test suite
```

> GitHub Actions CI runs Linux CPU tests, Tier-A ledger recomputation (`math-posttrain verify-results`), and offline `FakeEngine` evaluation and scoring. The GPU smoke test was manual. On Windows, in-process `MmrReward` runs without `signal.alarm` or an outer worker timeout. The evaluation `grading.Grader` enforces worker-process timeouts across platforms.

### Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `MATH_POSTTRAIN_DATA_DIR` | `./data` | Directory for downloaded benchmarks and prepared datasets |
| `MATH_POSTTRAIN_OUTPUT_DIR` | `./outputs` | Directory for training checkpoints, exports, and eval reports |
| `MATH_POSTTRAIN_CONFIG_DIR` | `./configs` | Custom configuration directory |
| `HF_ENDPOINT` | `https://huggingface.co` | Optional Hugging Face Hub mirror endpoint |

---

## License, Acknowledgements & Citation

- **Code License**: Released under the [Apache License 2.0](LICENSE).
- **Upstream Models & Datasets**: Built upon [`Qwen/Qwen2.5-7B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) (Apache-2.0) and public benchmarks/datasets (`simplescaling/s1K-1.1`, `Elliott/Openr1-Math-46k-8192`, `HuggingFaceH4/MATH-500`, `HuggingFaceH4/aime_2024`, `math-ai/aime25`, `math-ai/amc23`, `openai/gsm8k`); please follow each upstream resource's respective license.
- **Tooling**: Powered by `vLLM`, `TRL`, `PEFT`, `DeepSpeed`, `Liger-Kernel`, and `Math-Verify`.

```bibtex
@misc{xde10_qwen25_math_posttrain_2026,
  title  = {Qwen2.5-7B-Instruct Math Reasoning Post-Training (QFFT / SFT + LoRA-GRPO)},
  author = {XDE10},
  year   = {2026},
  url    = {https://github.com/XDE10/qwen2.5-7b-math-posttrain}
}
```
