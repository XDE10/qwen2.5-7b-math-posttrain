<a name="简体中文"></a>

[简体中文](#简体中文) · [English](#english)

# Qwen2.5-7B-Instruct 数学推理后训练（QFFT / SFT + LoRA-GRPO）

单卡 GPU 上完成的 `Qwen2.5-7B-Instruct` 数学推理后训练极简工程与实证研究，覆盖 **公开去污数据构建、单卡全参 QFFT/SFT（DeepSpeed ZeRO-2 CPU Offload + Liger）、单卡 LoRA-GRPO / MMR-DR-GRPO（TRL + 同卡 vLLM）、统一 32K 评测与按题配对统计检验**。

---

## 公开模型权重（Hugging Face）

训练成品已发布至 Hugging Face Hub，可直接通过 `transformers` / `peft` / `vLLM` 或本仓库一键拉取运行：

| 模型 | Hugging Face 仓库 | 形式与体积 | 竞赛 100 题 | 说明 |
|---|---|---|---:|---|
| **`R1 QFFT-750`（主线最终模型）** | [`XDE10/Qwen2.5-7B-Math-QFFT-R1`](https://huggingface.co/XDE10/Qwen2.5-7B-Math-QFFT-R1) | 全量 bf16（14.18 GiB） | **33.63%** | 比底座 `+7.56 pp` 统计显著（rev `2afcc63`） |
| **`MMR-50` LoRA Adapter** | [`XDE10/Qwen2.5-7B-Math-QFFT-R1-MMR50-LoRA`](https://huggingface.co/XDE10/Qwen2.5-7B-Math-QFFT-R1-MMR50-LoRA) | LoRA Adapter（616 MiB） | **34.50%** | 挂载于主模型之上，5/5 评测最均衡 RL 节点（rev `ec6c8a5`） |

---

## 核心实测结果（统一 32K 原生口径，`mean@n`，Tier-A 仓内可复算）

所有模型采用完全一致的 prompt token、原生 32K RoPE（无 YaRN；`qwen_math` 保持原生 4K）、`temperature=0.6`、`top_p=0.95`、逐题逐次固定种子与 `Math-Verify 0.9.0` 判分（优先截取最后一个 `<|im_start|>answer` 之后文本，缺失时再截取 `</think>` 之后文本，纯 Instruct 底座无标签时退回全文；优先匹配最后一个 `\boxed{}`，多框多解尝试去重拼接，无框时启用尾段表达式回退；无 LLM 复核；**完整五项每模型 4,599 条**，全部 8 个主表模型 `grader_failure_rate = 0.0`）。下表全部主结果与配对置信区间均为 **Tier-A（仓内零 GPU 复算）**，可直接运行 `math-posttrain verify-results` 从 [`results/per_problem_ledger.json`](results/per_problem_ledger.json) 独立核验：

| 模型 | AIME24 (×16) | AIME25 (×16) | AMC23 (×8) | **竞赛 100 题** | MATH-500 (×4) | GSM8K (×1) | 备注 |
|---|---:|---:|---:|---:|---:|---:|---|
| `Qwen/Qwen2.5-7B-Instruct`（原始底座） | 11.25% | 7.71% | 50.94% | **26.06%** | 76.80% | 91.58% | 固定 revision `a09a354`（Tier-A） |
| `lwl-uestc/QFFT-S1-7B`（公开 QFFT 锚点） | 20.83% | 16.04% | 61.25% | **35.56%** | 81.10% | 92.27% | 同口径重测（Tier-A） |
| `PJiNH/QFFT-repro-S1.1-SFT-7B`（公开 SFT） | 18.75% | 16.88% | 61.25% | **35.19%** | 81.70% | 92.34% | 准确率 Tier-A；输出长约 2× / GSM8K 2,191 tok（Tier-B） |
| `Qwen/Qwen2.5-Math-7B-Instruct`（4K 原生） | 12.29% | 11.46% | 55.63% | **29.38%** | 83.40% | 95.30% | 原生 4K 数学专用参考（Tier-A） |
| **自训 `R1 QFFT-750`（主线模型）** | **18.54%** | **14.79%** | **59.06%** | **33.63%** | **80.50%** | **91.43%** | **`+7.56 pp` `[+3.88, +11.44]`（Tier-A）** |
| **自训 `R1 + MMR-DR-GRPO 50 步`** | **18.75%** | **16.25%** | **60.00%** | **34.50%** | **80.35%** | **92.42%** | 比 QFFT `+0.88 pp` `[−1.38, +3.31]`（Tier-A） |

### 核心结论速览
- **全参 QFFT 取得统计显著提升且保持高长度效率**：基于历史 1,000 条去污 DeepSeek-R1 轨迹完成单卡全参 QFFT，竞赛 100 题由 `26.06% → 33.63%`（**`+7.56 pp`，95% CI `[+3.88, +11.44]`，`p < 0.001`，Tier-A**），MATH-500 由 `76.80% → 80.50%`（Tier-A）；相对官方 `QFFT-S1-7B` 差值为 `−1.94 pp`（95% CI `[−4.06, +0.06]`，区间跨零，Tier-A，不据此宣称等效）。在归档长度与分层汇总（Tier-B）中，跨数据集及 MATH-500 内部 Level 1–5 分层（Level 1 均值 `521` tok / 反思率 `7.6%`，Level 5 升至 `6,374` tok / `50.7%`；GSM8K `476` tok vs SFT `2,191` tok）均呈现“简单题短链、难题长思考”的长度效率特征。
- **RL 阶段诚实结论与机制诊断**：
  - `MMR-50`（位于 500 步调度前 50 步 warmup 窗口内）在全部 5 项上最均衡（竞赛 `34.50%`、GSM8K `92.42%`，Tier-A；归档 AIME24/25 `maj@16` 分别提升 `+6.7 / +10.0 pp`，Tier-B），但相对 QFFT 的配对 95% CI 跨零（`[−1.38, +3.31]`，Tier-A），不宣称额外显著涨分；
  - 将同卡 vLLM 重要性采样由 `sequence_mask` 改为 `token_mask` 后，在 2026 独立竞赛 59 题留出集（Tier-B 历史归档）上准确率差为 `+0.21 pp`（95% CI `[−2.54, +2.97]`，仍容许小幅退化），同时**平均输出缩短点估计为 −16.8%（绝对差 −1,743.5 token，95% CI `[−2,681.6, −841.9]` token）**；
  - 基于 311 步扩展遥测与离线重放（Tier-B 历史归档）提出 RL 停滞的机制诊断：16K `dr_grpo` 固定分母 + `1e-6` LoRA LR + `beta=0.04` 伴随 KL 钉在 `0.0022–0.0031`，叠加复合奖励在全对组中使 145/181 条正确作答获得负优势；各因素的独立因果权重留待后续单变量消融验证。

> **历史发布权重与当前公开配方边界**：详见 [`results/provenance.json`](results/provenance.json)。Hugging Face 已发布权重（`qfft_r1`、`mmr50_lora`）使用历史冻结的 v93 输入训练（1,000 条去污补齐 s1K-1.1，归档登记 `data_sha256: 047df3c8...`；400 条审校 OpenR1 冻结集 `52914cf8...`，见 commit `85f98e3`）。当前仓库一键脚本保持纯公开极简配方：`prepare-data --sft` 产出 **996 条**纯去重 s1K-1.1、`prepare-data --rl` 从固定 revision `bd025079093a` 确定性构建 400 题池、`configs/grpo/dapo_16k.json` 为更新后的 `token_mask` 示例配置（区别于历史 30 步 `sequence_mask` 试点）。

详细评测对照、溯源清单与技术复盘见 [`results/eval_summary.md`](results/eval_summary.md)、[`results/provenance.json`](results/provenance.json) 与 [实验报告](results/experiment_report.md)。

---

## 快速开始（Clone 即一键运行）

> - 所有路径均通过环境变量可配（默认读取 `./data/`，输出写入 `./outputs/`），零硬编码路径。国内网络可按需设置 `HF_ENDPOINT` 镜像。
> - 请为 `eval`、`train`、`rl` 三个阶段**分别创建独立的虚拟环境**（`vllm`、`trl` 与 `deepspeed` 各自锁定不同版本的 `vllm`/`transformers`）。**平台与 Python 要求**：CPU 开发/单测/账本复算支持 `Python >= 3.10`（Linux/macOS/Windows）；GPU `eval`（`vllm==0.33.0`）与 `rl`（`vllm==0.32.0`）需 **Linux + Python 3.11–3.12**。

### 1. 安装并自检（无需 GPU）

```bash
git clone https://github.com/XDE10/qwen2.5-7b-math-posttrain.git
cd qwen2.5-7b-math-posttrain

pip install -e ".[dev,data]" "math-verify[antlr4_13_2]==0.9.0"
math-posttrain doctor
math-posttrain verify-results
```

### 2. 一键推理演示（Transformers，直接调用已发布的 Hugging Face 模型）

> 本命令为轻量 Transformers 交互演示（默认最多生成 `4,096` 个新 token 且跳过特殊 token），不同于正式 32K 原生 RoPE vLLM 评测口径（AIME24 上 `R1 QFFT-750` 归档均长 `14,651` token）。

```bash
pip install -e ".[infer]"

# 使用主线 R1 QFFT-750 模型推理
math-posttrain infer --prompt "Find all real values of x such that x^2 - 5x + 6 = 0."

# 叠加 MMR-50 LoRA Adapter 推理（自动校验基座模型匹配）
math-posttrain infer --adapter mmr50_lora --prompt "Find the remainder when 2^100 is divided by 7."

# 仅限本机访问的 OpenAI 兼容 API 服务（需要 eval 环境）
vllm serve XDE10/Qwen2.5-7B-Math-QFFT-R1 --dtype bfloat16 --max-model-len 32768 --host 127.0.0.1 --port 8000
```

使用本地基座时，适配器需提供匹配的模型指纹或可核验的 Hugging Face 基座身份。只有在自行核对配对后才使用 `--allow-base-mismatch`。合并 LoRA 的 `merge-lora` 也执行同样的校验。

该 API 示例有意仅接受本机连接。绑定到非回环地址前，必须设置非空 API 密钥（`--api-key` 或 `VLLM_API_KEY`），在经过身份验证的反向代理处终止 TLS，仅允许受信任的客户端网络，并在网关实施请求大小、速率和并发限制；同时用防火墙阻止客户端直接访问后端端口。

### 3. 一键评测（自动下载 5 套固定 revision 评测集 + vLLM 生成 + Math-Verify 评分）

```bash
pip install -r requirements/eval.txt && pip install -e . --no-deps

# 评测已发布的主模型（支持注册表别名，或任意兼容 Qwen2.5 tokenizer 的 HF repo ID / 本地路径）
bash scripts/run_eval.sh qfft_r1 qfft_r1 full

# 对两个评测标签做按题配对 bootstrap 统计检验：
math-posttrain score --tags qfft_r1,base --compare qfft_r1:base --per-problem
```

评测会用目标 tokenizer 校验所有待评测提示。vLLM 生成会记录执行配置，包括指定的 attention backend。变更执行配置或重跑尚未记录这些字段的旧 vLLM 评测时，请使用新 tag。`maj@n` 会对所有已判分答案合并等价组，再选取得票最多的一组。单条判分或等价比较失败时，评分会停止，将故障写入 `score_failure.json`，并移除受影响评测集的摘要及所选报告目录里的旧汇总。一键脚本还会检查抽样覆盖。每个固定版本的数据集文件都有 300 秒的下载总时限。

### 4. 一键训练（自动从 Hugging Face 拉取公开数据并执行 13-gram 去污）

```bash
# 4a. 单卡全参 QFFT（保留系统匹配 CUDA 的 PyTorch，推荐 ≥80 GB 显存 + ≥128 GB 内存）
pip install -r requirements/train.txt && pip install -e . --no-deps
bash scripts/run_train_qfft.sh                       # 默认 configs/train/qfft_r1.json

# 4b. 单卡 LoRA-GRPO / MMR-DR-GRPO（默认直接从 HF 公开的 qfft_r1 启动）
pip install -r requirements/rl.txt && pip install -e . --no-deps
bash scripts/run_train_grpo.sh                       # 默认 configs/grpo/mmr_dr50.json
bash scripts/run_train_grpo.sh grpo/dapo_16k.json    # 或 DAPO-GRPO 配置
```

数据准备会在去污前校验评测缓存的哈希。如果缓存损坏，用 `math-posttrain prepare-data --benchmarks` 重建。每次新训练使用空输出目录。用 `--resume` 续跑时保持模型、tokenizer、训练数据和包括 `--max-steps` 在内的实际训练配置一致。每个保存完成的 checkpoint 都会记录运行 ID 和文件清单。续跑没有该记录的旧 checkpoint 时，先核对来源，再加 `--allow-legacy-resume`。

---

## GPU 实机验收

2026-11-30，在单张 NVIDIA L4 上对提交 `1717a2e` 完成了手动 GPU 验收。测试使用单层、约 977 万参数的最小 Qwen2 模型和固定版本的 Qwen2.5 tokenizer。

- **QFFT 断点续跑**。使用 DeepSpeed ZeRO-2 CPU offload 和 Liger，在 step 1 保存后中断，再恢复到 step 2。最终权重与不中断对照完全一致。改变 `--max-steps` 后续跑会被拒绝。
- **LoRA 合并**。在 CUDA 上训练一步得到 adapter，合并后重新加载。合并模型与挂载 adapter 时的 BF16 logits 最大绝对差为 `0.00390625`，重载后 `use_cache=True`。
- **vLLM 评测**。vLLM 0.33.0 使用 `FLASH_ATTN` 对一道题生成两次。续跑保留首条记录，并复现了缺失的一条输出。切换 backend 会被拒绝，Math-Verify 将两条输出均记为 `no_answer`。

同日也在 Colab G4（NVIDIA RTX PRO 6000 Blackwell Server Edition）上用 `f45891a` 通过了同样的最小模型验收。QFFT 续跑后权重再次与不中断对照完全一致，LoRA 合并的最大 logits 差值相同，vLLM 使用 `TRITON_ATTN` 完成了生成、补抽和 Math-Verify 评分。

这次验收覆盖最小模型的执行链路。完整 7B 训练与续跑、公开发布的 7B 基座和 adapter 配对、监督 SFT 与 GRPO/MMR 训练入口、正式 32K 评测准确率均未纳入本次验收。[实验报告](results/experiment_report.md#42-gpu-实机验收)

开发自检与离线评测请见 [贡献指南](.github/CONTRIBUTING.md)。

## 可选环境变量

| 变量 | 默认值 | 用途 |
|---|---|---|
| `MATH_POSTTRAIN_DATA_DIR` | `./data` | 评测集与训练集存放目录 |
| `MATH_POSTTRAIN_OUTPUT_DIR` | `./outputs` | 训练权重与评测结果输出目录 |
| `MATH_POSTTRAIN_CONFIG_DIR` | `./configs` | 自定义配置目录 |
| `HF_ENDPOINT` | `https://huggingface.co` | 可选 Hugging Face 镜像源地址 |

---

## 开源协议、致谢与引用

- **代码协议**：本仓库代码基于 [Apache License 2.0](LICENSE) 开源。Copyright 2026 XDE10.
- **上游模型与数据集**：基于 [`Qwen/Qwen2.5-7B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)（Apache-2.0）及公开数据集与评测集（`simplescaling/s1K-1.1`、`Elliott/Openr1-Math-46k-8192`、`HuggingFaceH4/MATH-500`、`HuggingFaceH4/aime_2024`、`math-ai/aime25`、`math-ai/amc23`、`openai/gsm8k`）构建，使用相关权重和数据时请遵守各自原始许可协议。
- **开源生态**：感谢 `vLLM`、`TRL`、`PEFT`、`DeepSpeed`、`Liger-Kernel` 与 `Math-Verify` 等开源社区项目。

```bibtex
@misc{xde10_qwen25_math_posttrain_2026,
  title  = {Qwen2.5-7B-Instruct Math Reasoning Post-Training (QFFT / SFT + LoRA-GRPO)},
  author = {XDE10},
  year   = {2026},
  url    = {https://github.com/XDE10/qwen2.5-7b-math-posttrain}
}
```

<a name="english"></a>

[简体中文](#简体中文) · [English](#english)

# Qwen2.5-7B-Instruct Math Reasoning Post-Training (QFFT / SFT + LoRA-GRPO)

Minimalist, zero-hardcoding single-GPU mathematical reasoning post-training pipeline and empirical study for `Qwen2.5-7B-Instruct`, covering **decontaminated public dataset preparation, single-GPU full-parameter QFFT/SFT (DeepSpeed ZeRO-2 CPU Offload + Liger), single-GPU LoRA-GRPO / MMR-DR-GRPO (TRL + colocated vLLM), unified 32K evaluation, and per-problem paired bootstrap testing**.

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

See [`results/eval_summary.md`](results/eval_summary.md), [`results/provenance.json`](results/provenance.json), and the [experiment report](results/experiment_report.md) (in Chinese) for full tables, provenance, and technical analysis.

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
```

### 2. One-Click Inference Demo (Transformers, Published Hugging Face Weights)

> This CLI is a quick Transformers demo (default `--max-new-tokens 4096`, `skip_special_tokens=True`), distinct from the formal 32K native-RoPE vLLM evaluation protocol (where AIME24 `R1 QFFT-750` averages `14,651` tokens).

```bash
pip install -e ".[infer]"

# Primary R1 QFFT-750 checkpoint
math-posttrain infer --prompt "Find all real values of x such that x^2 - 5x + 6 = 0."

# With companion MMR-50 LoRA adapter (base-adapter compatibility is verified automatically)
math-posttrain infer --adapter mmr50_lora --prompt "Find the remainder when 2^100 is divided by 7."

# Local-only OpenAI-compatible API server (requires the eval environment)
vllm serve XDE10/Qwen2.5-7B-Math-QFFT-R1 --dtype bfloat16 --max-model-len 32768 --host 127.0.0.1 --port 8000
```

For a local base, the adapter must carry a matching model fingerprint or a verifiable Hugging Face base identity. Use `--allow-base-mismatch` only when you have independently checked the pair. The same check applies to `merge-lora`.

The API example intentionally accepts connections only from the local host. Before binding to a non-loopback address, require a nonempty API key (`--api-key` or `VLLM_API_KEY`), terminate TLS at an authenticated reverse proxy, allowlist trusted client networks, enforce request-size, rate, and concurrency limits at the gateway, and firewall the backend port from direct access.

### 3. One-Click Evaluation (Auto-Fetch Benchmarks + vLLM 32K + Math-Verify)

```bash
pip install -r requirements/eval.txt && pip install -e . --no-deps

# Evaluate published checkpoint (accepts registry alias, or any Qwen2.5-tokenizer-compatible HF repo ID / local path)
bash scripts/run_eval.sh qfft_r1 qfft_r1 full

# Paired per-problem bootstrap comparison between two evaluated tags:
math-posttrain score --tags qfft_r1,base --compare qfft_r1:base --per-problem
```

All evaluated prompts are checked against the target tokenizer. vLLM generation records its execution settings, including the requested attention backend. Use a new tag when those settings change or when continuing a vLLM run whose saved identity predates these fields. `maj@n` considers all graded answers before choosing the largest equivalence group. If grading or equivalence comparison fails, scoring records the failure in `score_failure.json` and removes the affected benchmark summary and the previous aggregate report in the selected report directory. The one-click wrapper also checks draw coverage. Each pinned dataset download has a 300-second total deadline.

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

This check covered the small-fixture execution paths. Full-size 7B training and resume, the published 7B weight and adapter pair, the supervised SFT and GRPO/MMR training paths, and formal 32K benchmark accuracy remain outside its scope. [Experiment report](results/experiment_report.md#42-gpu-实机验收)

See the [contribution guide](.github/CONTRIBUTING.md) for development checks and the offline evaluation example.

## Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `MATH_POSTTRAIN_DATA_DIR` | `./data` | Directory for downloaded benchmarks and prepared datasets |
| `MATH_POSTTRAIN_OUTPUT_DIR` | `./outputs` | Directory for training checkpoints, exports, and eval reports |
| `MATH_POSTTRAIN_CONFIG_DIR` | `./configs` | Custom configuration directory |
| `HF_ENDPOINT` | `https://huggingface.co` | Optional Hugging Face Hub mirror endpoint |

---

## License, Acknowledgements & Citation

- **Code License**: Released under the [Apache License 2.0](LICENSE). Copyright 2026 XDE10.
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

---
