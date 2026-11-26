#!/usr/bin/env python3
"""Unified GRPO Reinforcement Learning trainer for Gemma-4-E2B-it on GSM8K-Hindi.

Supports BOTH modes via CLI flags:
1. SFT Warm-Start -> GRPO RL (default if `--sft-lora-dir` exists):
   Loads the trained SFT LoRA adapter (`is_trainable=True`, `peft_config=None`) and polishes it.
2. Pure GRPO RL from Base Model (`--no-sft-warmstart`):
   Initializes a fresh LoRA adapter on Gemma-4's 205 inner `Linear4bit` text-reasoning modules.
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
from peft import LoraConfig, PeftModel, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import GRPOConfig, GRPOTrainer

from common import (
    DEFAULT_BASE_MODEL,
    DEFAULT_GRPO_LORA_DIR,
    DEFAULT_SFT_LORA_DIR,
    NUMERIC_PATTERN,
    TEST_HOLDOUT_SEED,
    TEST_HOLDOUT_SIZE,
    canonicalize_number,
    extract_answer,
    extract_gold_from_solution,
    resolve_lora_leaf_modules,
    split_thinking_and_final,
)


def extract_text_from_completion(comp: Any) -> str:
    if isinstance(comp, str):
        return comp
    if isinstance(comp, list) and comp:
        last = comp[-1]
        if isinstance(last, dict):
            return str(last.get("content", ""))
    if isinstance(comp, dict):
        return str(comp.get("content", ""))
    return str(comp)


def build_rl_training_dataset(
    tokenizer: AutoTokenizer,
    is_gemma4: bool,
    max_train_samples: int = 600,
    seed: int = 2026,
) -> Dataset:
    """Build Question-Only RL prompt dataset strictly excluding the 200-question test split."""
    raw_ds = load_dataset("sarvamai/gsm8k-indic", "hi", split="test")
    rng_holdout = random.Random(TEST_HOLDOUT_SEED)
    holdout_set = set(rng_holdout.sample(range(len(raw_ds)), min(TEST_HOLDOUT_SIZE, len(raw_ds))))
    candidate_indices = [i for i in range(len(raw_ds)) if i not in holdout_set]

    rng = random.Random(seed)
    rng.shuffle(candidate_indices)
    if max_train_samples > 0:
        candidate_indices = candidate_indices[:max_train_samples]

    records = []
    for idx in candidate_indices:
        item = raw_ds[idx]
        q_hi = str(item.get("question", "")).strip()
        q_en = str(item.get("original_question", "")).strip()
        _, gold = extract_gold_from_solution(item.get("original_answer", ""), item.get("answer", ""))
        if not q_hi or not gold:
            continue

        for q_text in ([q_hi, q_en] if (idx % 5 == 0 and q_en) else [q_hi]):
            messages = [{"role": "user", "content": q_text}]
            try:
                prompt_str = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True, enable_thinking=True
                )
                if is_gemma4 and "<|think|>" not in prompt_str and "<|channel>thought" not in prompt_str:
                    messages = [{"role": "system", "content": "<|think|>"}, {"role": "user", "content": q_text}]
                    prompt_str = tokenizer.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True
                    )
            except TypeError:
                if is_gemma4:
                    messages = [{"role": "system", "content": "<|think|>"}, {"role": "user", "content": q_text}]
                prompt_str = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )

            records.append({"prompt": prompt_str, "ground_truth": gold})

    print(f"Prepared {len(records)} Question-Only RL prompts (excluded {len(holdout_set)} holdout questions).")
    return Dataset.from_list(records)


def make_reward_functions(
    tokenizer: AutoTokenizer,
    target_think_tokens: int = 160,
    max_completion_length: int = 448,
):
    """Composite GRPO reward: Accuracy + L1 Overthinking Tax + ShorterBetter SOL + Symbolic Density."""

    def accuracy_and_closure_reward(completions, ground_truth, **kwargs) -> list[float]:
        rewards: list[float] = []
        for comp, gold in zip(completions, ground_truth):
            text = extract_text_from_completion(comp)
            gold_norm = str(gold).strip()
            thinking, final, closed = split_thinking_and_final(text)
            if not closed:
                rewards.append(-1.0)
                continue
            _, _, pred_norm = extract_answer(final, thinking, allow_thinking_fallback=True)
            if pred_norm and pred_norm == gold_norm:
                rewards.append(2.0)
            else:
                think_nums = [canonicalize_number(m.group(0)) for m in NUMERIC_PATTERN.finditer(thinking)]
                rewards.append(0.3 if gold_norm in think_nums else -0.2)
        return rewards

    def length_and_sol_reward(completions, ground_truth, **kwargs) -> list[float]:
        think_lengths: list[int] = []
        is_correct_list: list[bool] = []
        closed_list: list[bool] = []

        for comp, gold in zip(completions, ground_truth):
            text = extract_text_from_completion(comp)
            gold_norm = str(gold).strip()
            thinking, final, closed = split_thinking_and_final(text)
            t_len = len(tokenizer.encode(thinking, add_special_tokens=False)) if thinking else max_completion_length
            _, _, pred_norm = extract_answer(final, thinking, allow_thinking_fallback=True) if closed else ("", "", "")
            corr = bool(closed and pred_norm and pred_norm == gold_norm)
            think_lengths.append(t_len)
            is_correct_list.append(corr)
            closed_list.append(closed)

        correct_lengths = [t for t, c in zip(think_lengths, is_correct_list) if c and t >= 8]
        min_correct_len = min(correct_lengths) if correct_lengths else None

        rewards: list[float] = []
        for t_len, corr, closed in zip(think_lengths, is_correct_list, closed_list):
            if not closed:
                rewards.append(-1.5)
                continue
            excess = max(0, t_len - target_think_tokens)
            base_len_score = 1.5 - (0.006 * excess)
            if corr:
                score = 0.0 if t_len < 8 else base_len_score
                if min_correct_len is not None and t_len == min_correct_len and t_len >= 8:
                    score += 1.0
            else:
                score = -0.003 * excess
            rewards.append(round(score, 4))
        return rewards

    def symbolic_math_density_reward(completions, **kwargs) -> list[float]:
        rewards: list[float] = []
        for comp in completions:
            text = extract_text_from_completion(comp)
            thinking, _, _ = split_thinking_and_final(text)
            if not thinking:
                rewards.append(-0.2)
                continue
            math_chars = len(re.findall(r"[0-9०-९+\-*/=<>().,]", thinking))
            dev_chars = len(re.findall(r"[\u0900-\u0965\u0970-\u097F]", thinking))
            total = max(len(thinking), 1)
            score = min(0.5, (math_chars / total) * 2.2 - (dev_chars / total) * 0.4)
            rewards.append(round(score, 4))
        return rewards

    return [accuracy_and_closure_reward, length_and_sol_reward, symbolic_math_density_reward]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--sft-lora-dir", default=DEFAULT_SFT_LORA_DIR, help="SFT LoRA adapter to warm-start from")
    parser.add_argument("--no-sft-warmstart", action="store_true", help="Train pure GRPO RL from base model")
    parser.add_argument("--output-dir", default=DEFAULT_GRPO_LORA_DIR)
    parser.add_argument("--max-train-samples", type=int, default=600)
    parser.add_argument("--max-steps", type=int, default=120)
    parser.add_argument("--num-generations", type=int, default=4)
    parser.add_argument("--max-completion-length", type=int, default=448)
    parser.add_argument("--target-think-tokens", type=int, default=160, help="Target thinking tokens (use 220-240 for accuracy-focused SFT->RL)")
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--resume-from-checkpoint", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for GRPO training.")
    torch.cuda.set_device(args.gpu_id)

    is_local = Path(args.model).exists()
    is_gemma4 = "gemma-4" in args.model.lower() or "gemma4" in args.model.lower()

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True, local_files_only=is_local)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    train_dataset = build_rl_training_dataset(
        tokenizer=tokenizer, is_gemma4=is_gemma4, max_train_samples=args.max_train_samples, seed=args.seed
    )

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

    sft_path = Path(args.sft_lora_dir) if (args.sft_lora_dir and not args.no_sft_warmstart) else None
    using_sft = bool(sft_path and sft_path.exists() and (sft_path / "adapter_config.json").exists())

    if using_sft:
        print(f"Warm-starting GRPO RL from SFT LoRA adapter: {sft_path.resolve()}")
        model = PeftModel.from_pretrained(model, str(sft_path), is_trainable=True)
        model.print_trainable_parameters()
        peft_cfg = None
        effective_lr = args.learning_rate if args.learning_rate is not None else 2e-5
    else:
        print("Initializing fresh LoRA adapter from base model (Pure GRPO RL).")
        leaf_modules = resolve_lora_leaf_modules(model)
        peft_cfg = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=leaf_modules,
        )
        effective_lr = args.learning_rate if args.learning_rate is not None else 5e-5

    reward_funcs = make_reward_functions(
        tokenizer, target_think_tokens=args.target_think_tokens, max_completion_length=args.max_completion_length
    )

    valid_fields = {f.name for f in dataclasses.fields(GRPOConfig)}
    candidate_kwargs: dict[str, Any] = {
        "output_dir": args.output_dir,
        "learning_rate": effective_lr,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": args.num_generations,
        "num_generations": args.num_generations,
        "max_completion_length": args.max_completion_length,
        "max_prompt_length": 512,
        "max_steps": args.max_steps,
        "logging_steps": 5,
        "save_steps": 40,
        "bf16": True,
        "gradient_checkpointing": True,
        "optim": "paged_adamw_8bit",
        "lr_scheduler_type": "cosine",
        "warmup_steps": max(1, int(args.max_steps * 0.05)),
        "beta": 0.01 if using_sft else 0.005,
        "temperature": 0.9 if using_sft else 1.1,
        "report_to": "none",
        "seed": args.seed,
    }
    training_args = GRPOConfig(**{k: v for k, v in candidate_kwargs.items() if k in valid_fields})

    trainer_params = set(inspect.signature(GRPOTrainer.__init__).parameters.keys())
    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "reward_funcs": reward_funcs,
        "args": training_args,
        "train_dataset": train_dataset,
    }
    if peft_cfg is not None:
        trainer_kwargs["peft_config"] = peft_cfg
    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_params:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = GRPOTrainer(**trainer_kwargs)
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)

    os.makedirs(args.output_dir, exist_ok=True)
    trainer.model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"\nGRPO LoRA adapter saved to: {Path(args.output_dir).resolve()}")


if __name__ == "__main__":
    main()
