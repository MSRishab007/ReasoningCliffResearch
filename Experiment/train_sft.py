#!/usr/bin/env python3
"""Train local Gemma-4-E2B-it via 4-bit QLoRA SFT on compressed symbolic thinking traces.

Features:
- Exact Question-Only prompt format matching E11/E12 evaluation in `evaluate.py`.
- Distills reference GSM8K solutions into compact ~50-80 token equation steps.
- Automatic inner `Linear4bit` leaf-module resolution for Gemma 4.
- Strictly excludes the 200-question holdout test set (SEED=42).
"""
from __future__ import annotations

import argparse
import dataclasses
import inspect
import os
import random
import re
from pathlib import Path
from typing import Any

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["HF_HUB_DISABLE_XET"] = "1"

import torch
from datasets import Dataset, load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from trl import SFTTrainer

from common import (
    DEFAULT_BASE_MODEL,
    DEFAULT_SFT_LORA_DIR,
    TEST_HOLDOUT_SEED,
    TEST_HOLDOUT_SIZE,
    extract_gold_from_solution,
    resolve_lora_leaf_modules,
)


def compress_solution_to_equations(orig_en_sol: str, hi_sol: str) -> tuple[str, str]:
    """Extract concise step-by-step equations from GSM8K reference solution."""
    sol_en = str(orig_en_sol or "")
    sol_hi = str(hi_sol or "")
    _, final_num = extract_gold_from_solution(sol_en, sol_hi)

    body = sol_en.split("####")[0].strip() if sol_en else sol_hi.split("####")[0].strip()
    body_clean = re.sub(r"<<([^<>]+)>>", r" [\1] ", body)
    lines = [ln.strip() for ln in re.split(r"[.\n]+", body_clean) if ln.strip() and re.search(r"\d", ln)]

    compact_lines = [f"Step {i}: {ln}." for i, ln in enumerate(lines[:6], start=1)]
    compact_lines.append(f"Answer: {final_num}")
    return "\n".join(compact_lines), final_num


def build_sft_dataset(tokenizer: AutoTokenizer, is_gemma4: bool, max_samples: int = 1119) -> Dataset:
    """Build bilingual Question-Only SFT dataset strictly excluding the 200 test questions."""
    raw_ds = load_dataset("sarvamai/gsm8k-indic", "hi", split="test")
    rng_holdout = random.Random(TEST_HOLDOUT_SEED)
    holdout_indices = set(rng_holdout.sample(range(len(raw_ds)), min(TEST_HOLDOUT_SIZE, len(raw_ds))))
    train_indices = [i for i in range(len(raw_ds)) if i not in holdout_indices][:max_samples]

    print(
        f"Excluded {len(holdout_indices)} holdout test questions; "
        f"formatting {len(train_indices)} non-overlapping training pairs (Hindi + English)."
    )

    records = []
    for idx in train_indices:
        item = raw_ds[idx]
        q_hi = str(item.get("question", "")).strip()
        q_en = str(item.get("original_question", "")).strip()
        compact_thought, final_num = compress_solution_to_equations(
            item.get("original_answer", ""), item.get("answer", "")
        )
        if not final_num:
            continue

        for q_text, ans_cue in [
            (q_hi, f"अंतिम उत्तर: \\boxed{{{final_num}}}"),
            (q_en, f"Final Answer: \\boxed{{{final_num}}}"),
        ]:
            if not q_text:
                continue
            messages = [{"role": "user", "content": q_text}]
            try:
                base_prompt = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True, enable_thinking=True
                )
                if is_gemma4 and "<|think|>" not in base_prompt and "<|channel>thought" not in base_prompt:
                    messages = [{"role": "system", "content": "<|think|>"}, {"role": "user", "content": q_text}]
                    base_prompt = tokenizer.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True
                    )
            except TypeError:
                if is_gemma4:
                    messages = [{"role": "system", "content": "<|think|>"}, {"role": "user", "content": q_text}]
                base_prompt = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )

            if is_gemma4:
                if base_prompt.rstrip().endswith("<|channel>thought"):
                    full_text = f"{base_prompt}\n{compact_thought}<channel|>{ans_cue}<turn|><eos>"
                else:
                    full_text = f"{base_prompt}<|channel>thought\n{compact_thought}<channel|>{ans_cue}<turn|><eos>"
            else:
                full_text = f"{base_prompt}<think>\n{compact_thought}\n</think>\n\n{ans_cue}"

            records.append({"text": full_text})

    random.Random(2026).shuffle(records)
    print(f"Prepared {len(records)} bilingual SFT training examples.")
    return Dataset.from_list(records)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--output-dir", default=DEFAULT_SFT_LORA_DIR)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1.5e-4)
    parser.add_argument("--gpu-id", type=int, default=0)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for SFT training.")
    torch.cuda.set_device(args.gpu_id)

    is_local = Path(args.model).exists()
    is_gemma4 = "gemma-4" in args.model.lower() or "gemma4" in args.model.lower()

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True, local_files_only=is_local)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_dataset = build_sft_dataset(tokenizer, is_gemma4=is_gemma4)

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    try:
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            dtype=torch.bfloat16,
            quantization_config=bnb_config,
            device_map={"": args.gpu_id},
            low_cpu_mem_usage=True,
            attn_implementation="sdpa",
            local_files_only=is_local,
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            torch_dtype=torch.bfloat16,
            quantization_config=bnb_config,
            device_map={"": args.gpu_id},
            low_cpu_mem_usage=True,
            attn_implementation="sdpa",
            local_files_only=is_local,
        )

    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    leaf_modules = resolve_lora_leaf_modules(model)
    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=leaf_modules,
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    try:
        from trl import SFTConfig
        cfg_cls = SFTConfig
    except ImportError:
        cfg_cls = TrainingArguments

    valid_fields = {f.name for f in dataclasses.fields(cfg_cls)}
    raw_kwargs: dict[str, Any] = {
        "output_dir": args.output_dir,
        "per_device_train_batch_size": 2,
        "gradient_accumulation_steps": 8,
        "learning_rate": args.learning_rate,
        "num_train_epochs": args.epochs,
        "logging_steps": 10,
        "save_strategy": "epoch",
        "bf16": True,
        "gradient_checkpointing": True,
        "optim": "paged_adamw_8bit",
        "lr_scheduler_type": "cosine",
        "warmup_steps": 15,
        "dataset_text_field": "text",
        "max_seq_length": 512,
        "max_length": 512,
        "report_to": "none",
    }
    filtered_kwargs = {k: v for k, v in raw_kwargs.items() if k in valid_fields}
    training_args = cfg_cls(**filtered_kwargs)

    sft_params = set(inspect.signature(SFTTrainer.__init__).parameters.keys())
    sft_kwargs: dict[str, Any] = {
        "model": model,
        "train_dataset": train_dataset,
        "args": training_args,
    }
    if "processing_class" in sft_params:
        sft_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in sft_params:
        sft_kwargs["tokenizer"] = tokenizer
    if "dataset_text_field" in sft_params and "dataset_text_field" not in filtered_kwargs:
        sft_kwargs["dataset_text_field"] = "text"

    trainer = SFTTrainer(**sft_kwargs)
    print("Starting 4-bit QLoRA SFT Compressed-Thinking Training...")
    trainer.train()

    os.makedirs(args.output_dir, exist_ok=True)
    trainer.model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"\nSFT Compressed LoRA adapter saved to: {Path(args.output_dir).resolve()}")


if __name__ == "__main__":
    main()
