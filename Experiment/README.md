# Multilingual LLM Reasoning Compression (Gemma-4-E2B-it)

Clean, self-contained codebase for evaluating and compressing Hindi (`hi`) and English (`en`) Chain-of-Thought reasoning on `google/gemma-4-E2B-it` (`sarvamai/gsm8k-indic`) using 4-bit NF4 QLoRA on a single 16 GB GPU (RTX 5060 Ti).

---

## What Changed in This Cleanup (17 Files -> 6 Clean Scripts)

All one-off repair scripts (`fix_from_thinking_tail.py`, `fix_rl_results.py`, `fix_sft_res.py`, `inspect_and_report.py`, `repair_result_summary.py`) and duplicate trainer versions (`train_grpo_rl_hindi.py`, `v2`, `v3`) have been consolidated and their root causes fixed directly in the core pipeline:

| Clean File | Replaces | Key Root-Cause Fixes Included |
| :--- | :--- | :--- |
| **`common.py`** | Copy-pasted helpers across 10+ files, `prepare_dataset.py` | Single source of truth for digit normalization, unified `extract_answer()`, `sample_size <= 0` dataset fix, Gemma-4 `Linear4bit` leaf-module scanner, and safe summary aggregation. |
| **`evaluate.py`** | `run_baseline_E11_E12.py`, `test_grpo_rl_hindi.py`, `run_experiments.py`, all `fix_*.py` | Handles **both** baseline and any `--lora-dir` adapter; Phase 2 always injects a strict numeric `\boxed{` cue with greedy decoding (`max_new_tokens=24`) so answers never truncate; shares Phase 1 between E11 & E12 on natural finishes (~2x faster). |
| **`train_sft.py`** | `train_sft_compressed_hindi.py` | Cross-lingual equation distillation SFT matching the exact Question-Only E11/E12 prompt format; strictly excludes the 200-question test holdout (`SEED=42`). |
| **`train_grpo.py`** | `train_grpo_rl_hindi.py`, `_v2.py`, `_sft_hindi_v3.py` | Single unified GRPO trainer supporting **both** SFT warm-start (`--sft-lora-dir`, default) and Pure RL from base (`--no-sft-warmstart`); dataclass-safe `GRPOConfig` (`warmup_steps`). |
| **`report_compare.py`** | `generate_rl_vs_baseline_report.py`, `generate_report.py` | Pairwise matched-question CSV + interactive HTML dashboard with side-by-side thinking trace diff viewer. |
| **`report_pareto.py`** | `generate_multi-model_compare.py`, `results.py` | Multi-model apples-to-apples CSV + interactive 4-panel Pareto HTML dashboard across any number of runs. |

---

## 1. Environment Setup (Windows PowerShell)

Activate your virtual environment and verify packages + CUDA:

```powershell
& "C:\Users\admin\Documents\AgenticAI-project\.venv\Scripts\Activate.ps1"
pip install -U torch transformers "trl>=0.15.0" peft bitsandbytes accelerate datasets pandas

# Optional: Prevent VRAM fragmentation / Windows driver spillover on 16 GB GPUs
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"
# Optional: Faster Hugging Face Hub access
# $env:HF_TOKEN = "hf_your_token_here"
```

Verify GPU readiness:

```powershell
python -c "import torch, trl, peft, pandas; print('CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0))"
```

---

## 2. Step-by-Step Execution Guide

### Step 1: Run the Untuned Baseline Evaluation
Runs **E11 (`answer_trigger`)**, **E12 (`answer_trigger_forced`)**, and **E3 (`native`)** on the held-out 200 paired Hindi/English questions (`SEED=42`):

```powershell
python .\evaluate.py --max-questions 200 --output results/baseline_results.csv --summary results/baseline_summary.csv
```
- Pass `--max-questions 50` for a quick run, or `--max-questions 0` to run all 1,319 questions.
- Press `Ctrl+C` at any time; re-running the exact same command automatically resumes from the last completed row (or pass `--overwrite` to back up and start fresh).

---

### Step 2: Train Compressed-Thinking SFT (Stage 1)
Distills concise equation traces (~50–80 thinking tokens) on the 1,119 non-overlapping training questions (~20 minutes on RTX 5060 Ti):

```powershell
python .\train_sft.py --epochs 2 --learning-rate 1.5e-4
```
Default output adapter: `C:\Users\admin\Documents\AgenticAI-project\local_models\gemma-4-E2B-it-sft-compressed-lora`

Evaluate the SFT adapter immediately:

```powershell
python .\evaluate.py `
  --lora-dir "C:\Users\admin\Documents\AgenticAI-project\local_models\gemma-4-E2B-it-sft-compressed-lora" `
  --output results/sft_results.csv `
  --summary results/sft_summary.csv `
  --max-questions 50
```

---

### Step 3: Train GRPO Reinforcement Learning (Stage 2)

#### Option A — SFT-Warm-Started GRPO RL (Recommended)
Automatically loads the SFT adapter from Step 2 (`is_trainable=True`) and polishes it with GRPO. Use `--target-think-tokens 220` with `--learning-rate 1e-5` to improve accuracy without over-compressing below ~125 tokens:

```powershell
python .\train_grpo.py `
  --sft-lora-dir "C:\Users\admin\Documents\AgenticAI-project\local_models\gemma-4-E2B-it-sft-compressed-lora" `
  --output-dir "C:\Users\admin\Documents\AgenticAI-project\local_models\gemma-4-E2B-it-sft-grpo-lora" `
  --max-steps 120 `
  --target-think-tokens 220 `
  --learning-rate 1e-5
```

#### Option B — Pure GRPO RL (From Untuned Base Model)
Ignore any SFT adapter and train a fresh LoRA adapter directly on the base model:

```powershell
python .\train_grpo.py `
  --no-sft-warmstart `
  --output-dir "C:\Users\admin\Documents\AgenticAI-project\local_models\gemma-4-E2B-it-pure-grpo-lora" `
  --max-steps 200 `
  --target-think-tokens 240 `
  --learning-rate 5e-5
```

---

### Step 4: Evaluate Your Trained GRPO Model (or Any Checkpoint)

```powershell
# Evaluate final GRPO adapter:
python .\evaluate.py `
  --lora-dir "C:\Users\admin\Documents\AgenticAI-project\local_models\gemma-4-E2B-it-sft-grpo-lora" `
  --output results/sft_grpo_results.csv `
  --summary results/sft_grpo_summary.csv `
  --max-questions 50

# Evaluate an intermediate checkpoint (e.g., checkpoint-40 or checkpoint-80):
python .\evaluate.py `
  --lora-dir "C:\Users\admin\Documents\AgenticAI-project\local_models\gemma-4-E2B-it-sft-grpo-lora\checkpoint-40" `
  --output results/sft_grpo_ckpt40_results.csv `
  --summary results/sft_grpo_ckpt40_summary.csv `
  --max-questions 50
```

---

### Step 5: Generate Interactive HTML & CSV Reports

#### A. Pairwise Report (Baseline vs. One Trained Model + Trace Diff Viewer)
```powershell
python .\report_compare.py `
  --baseline results/baseline_results.csv `
  --eval results/sft_grpo_results.csv `
  --base-label "Baseline" `
  --eval-label "SFT + GRPO RL" `
  --out-csv results/baseline_vs_sft_grpo.csv `
  --out-html results/baseline_vs_sft_grpo.html
```

#### B. Multi-Model Pareto Report (All Models on Exact Matched Questions)
```powershell
python .\report_pareto.py `
  --runs `
    Baseline=results/baseline_results.csv `
    Pure_GRPO=results/pure_grpo_results.csv `
    SFT_Only=results/sft_results.csv `
    SFT_GRPO=results/sft_grpo_results.csv `
  --out-csv results/multi_model_comparison.csv `
  --out-html results/multi_model_pareto_report.html
```

Open any generated `.html` file directly in your browser to explore interactive charts and side-by-side reasoning traces.
