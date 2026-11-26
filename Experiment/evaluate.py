#!/usr/bin/env python3
"""Unified evaluation runner for both the untuned base model and any trained LoRA adapter
(SFT, Pure GRPO RL, SFT+GRPO RL, or individual checkpoints) across E11, E12, and E3.

Key fixes built in (eliminating all post-hoc fix_*.py scripts):
1. Phase 2 always appends a strict numeric-only cue (`\\boxed{`) with greedy decoding
   (`do_sample=False`, max 24 tokens) so Gemma-4 outputs the exact number cleanly instead
   of a truncated 128-token Markdown tutorial.
2. Shares Phase 1 between E11 and E12 whenever thinking terminates naturally (saving ~50% GPU time).
3. Uses unified `common.extract_answer()` with thinking-conclusion fallback on forced/truncated runs.
4. Supports auto-resume, `--overwrite` (with backup), `--max-questions 0` (all 1,319), and delta printout.
"""
from __future__ import annotations

import argparse
import csv
import os
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["HF_HUB_DISABLE_XET"] = "1"

import pandas as pd
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from common import (
    CSV_FIELDS,
    DEFAULT_BASE_MODEL,
    DEFAULT_DATASET_CSV,
    DEFAULT_DTYPE_NAME,
    TECHNIQUES,
    compute_target_script_ratio,
    extract_answer,
    prepare_paired_hi_en_dataset,
    split_thinking_and_final,
    write_summary,
)


@dataclass
class Generation:
    raw: str
    thinking: str
    final: str
    input_tokens: int
    output_tokens: int
    thinking_tokens: int
    final_tokens: int
    latency_seconds: float
    thinking_generation_time_seconds: float
    answer_generation_time_seconds: float
    answer_trigger_text: str
    answer_trigger_injected: bool
    thinking_stop_reason: str
    answer_generation_status: str
    thinking_timing_scope: str


class ReasoningEvaluator:
    """Loads 4-bit NF4 base model (+ optional LoRA adapter) and runs E3, E11, and E12."""

    def __init__(
        self,
        base_model_id: str,
        lora_dir: str | None = None,
        max_new_tokens: int = 800,
        answer_max_new_tokens: int = 24,
        gpu_id: int = 0,
    ) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU is required for evaluation.")
        torch.cuda.set_device(gpu_id)
        self.device = torch.device(f"cuda:{gpu_id}")
        self.gpu_name = torch.cuda.get_device_name(gpu_id)
        self.max_new_tokens = max_new_tokens
        self.answer_max_new_tokens = answer_max_new_tokens
        self.is_gemma4 = "gemma-4" in base_model_id.lower() or "gemma4" in base_model_id.lower()
        is_local = Path(base_model_id).exists()

        print(f"Loading tokenizer from: {base_model_id}")
        self.tokenizer = AutoTokenizer.from_pretrained(base_model_id, use_fast=True, local_files_only=is_local)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

        print(f"Loading base model in 4-bit NF4 + BF16 compute on {self.device} ({self.gpu_name})...")
        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                base_model_id,
                dtype=torch.bfloat16,
                quantization_config=bnb_config,
                device_map={"": gpu_id},
                low_cpu_mem_usage=True,
                attn_implementation="sdpa",
                local_files_only=is_local,
            )
        except TypeError:
            self.model = AutoModelForCausalLM.from_pretrained(
                base_model_id,
                torch_dtype=torch.bfloat16,
                quantization_config=bnb_config,
                device_map={"": gpu_id},
                low_cpu_mem_usage=True,
                attn_implementation="sdpa",
                local_files_only=is_local,
            )

        if lora_dir:
            adapter_path = Path(lora_dir)
            if not adapter_path.exists():
                raise FileNotFoundError(f"LoRA adapter directory not found: {adapter_path}")
            print(f"Attaching LoRA adapter from: {adapter_path.resolve()}")
            self.model = PeftModel.from_pretrained(self.model, str(adapter_path), is_trainable=False)
            self.model_label = f"{Path(base_model_id).name}+{adapter_path.name}"
        else:
            self.model_label = Path(base_model_id).name

        self.model.eval()

        # Resolve EOS & end-of-thinking token IDs
        self.eos_token_ids: set[int] = set()
        if self.tokenizer.eos_token_id is not None:
            self.eos_token_ids.add(int(self.tokenizer.eos_token_id))
        gen_eos = getattr(self.model.generation_config, "eos_token_id", None)
        if isinstance(gen_eos, int):
            self.eos_token_ids.add(gen_eos)
        elif isinstance(gen_eos, (list, tuple, set)):
            self.eos_token_ids.update(int(x) for x in gen_eos if x is not None)

        self.think_end_str = "<channel|>" if self.is_gemma4 else "</think>"
        end_ids = self.tokenizer.encode(self.think_end_str, add_special_tokens=False)
        self.think_end_token_id = int(end_ids[-1]) if end_ids else int(self.tokenizer.eos_token_id)
        print(f"Ready: {self.model_label} | think_end='{self.think_end_str}' (id={self.think_end_token_id})")

    @staticmethod
    def _set_seed(seed: int) -> None:
        random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    @staticmethod
    def _strip_special(text: str) -> str:
        return re.sub(
            r"(?:<\|?turn\|?>|<\|?end\|?>|<eos>|<bos>|<\|endoftext\|>|<\|im_end\|>)",
            "",
            str(text or ""),
        ).strip()

    def _format_inputs(self, prompt: str) -> dict[str, torch.Tensor]:
        messages = [{"role": "user", "content": prompt}]
        try:
            text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=True
            )
            if self.is_gemma4 and "<|think|>" not in text and "<|channel>thought" not in text:
                messages = [{"role": "system", "content": "<|think|>"}, {"role": "user", "content": prompt}]
                text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        except TypeError:
            if self.is_gemma4:
                messages = [{"role": "system", "content": "<|think|>"}, {"role": "user", "content": prompt}]
            text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return self.tokenizer(text, return_tensors="pt").to(self.device)

    def _sample_kwargs(self, seed: int) -> dict[str, Any]:
        self._set_seed(seed)
        if self.is_gemma4:
            return {
                "do_sample": True,
                "temperature": 1.0,
                "top_p": 0.95,
                "top_k": 64,
                "pad_token_id": self.tokenizer.pad_token_id,
                "use_cache": True,
            }
        return {
            "do_sample": True,
            "temperature": 0.6,
            "top_p": 0.95,
            "pad_token_id": self.tokenizer.pad_token_id,
            "use_cache": True,
        }

    def _timed_generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        max_new_tokens: int,
        gen_kwargs: dict[str, Any],
        eos_token_id: int | list[int] | None = None,
    ) -> tuple[torch.Tensor, float]:
        kwargs = dict(gen_kwargs)
        if eos_token_id is not None:
            kwargs["eos_token_id"] = eos_token_id
        torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        with torch.inference_mode():
            seq = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                **kwargs,
            )
        torch.cuda.synchronize(self.device)
        return seq, time.perf_counter() - t0

    def generate_single_call(self, prompt: str, seed: int) -> Generation:
        """E3: Single-call native generation."""
        inputs = self._format_inputs(prompt)
        base_ids = inputs["input_ids"]
        base_mask = inputs.get("attention_mask", torch.ones_like(base_ids))
        in_tok = int(base_ids.shape[-1])

        seq, elapsed = self._timed_generate(
            base_ids, base_mask, self.max_new_tokens, self._sample_kwargs(seed)
        )
        out_ids = seq[0, in_tok:]
        raw = self.tokenizer.decode(out_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        thinking, final, closed = split_thinking_and_final(raw)
        thinking = self._strip_special(thinking)
        final = self._strip_special(final)

        think_tok = len(self.tokenizer.encode(thinking, add_special_tokens=False)) if thinking else 0
        final_tok = len(self.tokenizer.encode(final, add_special_tokens=False)) if final else 0

        return Generation(
            raw=raw,
            thinking=thinking,
            final=final,
            input_tokens=in_tok,
            output_tokens=int(out_ids.numel()),
            thinking_tokens=think_tok,
            final_tokens=final_tok,
            latency_seconds=elapsed,
            thinking_generation_time_seconds=elapsed,
            answer_generation_time_seconds=0.0,
            answer_trigger_text="",
            answer_trigger_injected=False,
            thinking_stop_reason="natural_think_end" if closed else "max_new_tokens_without_think_end",
            answer_generation_status="single_call_complete" if closed else "single_call_truncated",
            thinking_timing_scope="combined_single_call",
        )

    def generate_two_phase_trigger(
        self, prompt: str, seed: int, lang_code: str, force_close_on_limit: bool
    ) -> Generation:
        """E11 (force_close_on_limit=False) and E12 (force_close_on_limit=True).
        Phase 2 always pre-fills a strict numeric `\\boxed{` cue with greedy decoding
        so Gemma-4 emits the exact number cleanly in ~3-10 tokens.
        """
        inputs = self._format_inputs(prompt)
        base_ids = inputs["input_ids"]
        base_mask = inputs.get("attention_mask", torch.ones_like(base_ids))
        in_tok = int(base_ids.shape[-1])

        phase1_eos = sorted(self.eos_token_ids | {self.think_end_token_id})
        p1_seq, p1_time = self._timed_generate(
            base_ids, base_mask, self.max_new_tokens, self._sample_kwargs(seed), eos_token_id=phase1_eos
        )
        p1_ids = p1_seq[0, in_tok:]
        p1_raw = self.tokenizer.decode(p1_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        p1_list = [int(x) for x in p1_ids.tolist()]

        if p1_list and p1_list[-1] == self.think_end_token_id:
            stop_reason = "natural_think_end"
        elif p1_list and p1_list[-1] in self.eos_token_ids:
            stop_reason = "eos_before_think_end"
        elif len(p1_list) >= self.max_new_tokens:
            stop_reason = "max_new_tokens_without_think_end"
        else:
            stop_reason = "generation_ended_without_think_end"

        thinking, _, _ = split_thinking_and_final(p1_raw)
        thinking = self._strip_special(thinking)
        think_tok = len(self.tokenizer.encode(thinking, add_special_tokens=False)) if thinking else 0

        run_phase2 = (stop_reason == "natural_think_end") or (
            force_close_on_limit and stop_reason == "max_new_tokens_without_think_end"
        )
        inject_close = force_close_on_limit and (stop_reason == "max_new_tokens_without_think_end")

        if not run_phase2:
            return Generation(
                raw=p1_raw,
                thinking=thinking,
                final="",
                input_tokens=in_tok,
                output_tokens=int(p1_ids.numel()),
                thinking_tokens=think_tok,
                final_tokens=0,
                latency_seconds=p1_time,
                thinking_generation_time_seconds=p1_time,
                answer_generation_time_seconds=0.0,
                answer_trigger_text="",
                answer_trigger_injected=False,
                thinking_stop_reason=stop_reason,
                answer_generation_status="skipped_thinking_truncated",
                thinking_timing_scope="isolated_thinking_phase",
            )

        # Always append strict numeric-only trigger with pre-filled \boxed{ in Phase 2
        trigger_cue = "अंतिम उत्तर: \\boxed{" if lang_code == "hi" else "Final Answer: \\boxed{"
        cue_ids = self.tokenizer.encode(f"\n{trigger_cue}", add_special_tokens=False)
        cue_tensor = torch.tensor([cue_ids], dtype=base_ids.dtype, device=self.device)

        if inject_close:
            close_tensor = torch.tensor([[self.think_end_token_id]], dtype=base_ids.dtype, device=self.device)
            p2_input = torch.cat([base_ids, p1_ids.unsqueeze(0), close_tensor, cue_tensor], dim=1)
            transition_str = f"{self.think_end_str}\n{trigger_cue}"
        else:
            p2_input = torch.cat([base_ids, p1_ids.unsqueeze(0), cue_tensor], dim=1)
            transition_str = f"\n{trigger_cue}"

        p2_mask = torch.ones_like(p2_input)
        p2_kwargs = {
            "do_sample": False,
            "pad_token_id": self.tokenizer.pad_token_id,
            "use_cache": True,
        }
        p2_seq, p2_time = self._timed_generate(
            p2_input, p2_mask, self.answer_max_new_tokens, p2_kwargs
        )
        p2_ids = p2_seq[0, p2_input.shape[-1]:]
        p2_raw = self.tokenizer.decode(p2_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()
        final = f"{trigger_cue}{p2_raw}"
        if "}" not in p2_raw:
            final += "}"

        final_tok = len(self.tokenizer.encode(final, add_special_tokens=False)) if final else 0
        total_out_tok = int(p1_ids.numel() + p2_ids.numel() + (1 if inject_close else 0))

        return Generation(
            raw=p1_raw + transition_str + p2_raw,
            thinking=thinking,
            final=final,
            input_tokens=in_tok,
            output_tokens=total_out_tok,
            thinking_tokens=think_tok,
            final_tokens=final_tok,
            latency_seconds=p1_time + p2_time,
            thinking_generation_time_seconds=p1_time,
            answer_generation_time_seconds=p2_time,
            answer_trigger_text=transition_str,
            answer_trigger_injected=True,
            thinking_stop_reason="max_new_tokens_forced_close" if inject_close else "natural_think_end",
            answer_generation_status=(
                "generated_after_forced_think_close"
                if inject_close
                else "generated_after_natural_think_end"
            ),
            thinking_timing_scope="isolated_two_phase",
        )


def build_prompt(technique: str, question_text: str, lang_code: str) -> str:
    if technique in {"answer_trigger", "answer_trigger_forced"}:
        return question_text
    if technique == "native":
        if lang_code == "hi":
            return "इस प्रश्न का उत्तर दें। अंतिम उत्तर स्पष्ट रूप से लिखें।\n\nप्रश्न:\n" + question_text
        return "Answer this question. Write the final answer clearly.\n\nQuestion:\n" + question_text
    raise ValueError(f"Unknown technique: {technique}")


def append_csv(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in CSV_FIELDS})


def print_delta_vs_baseline(baseline_summary_path: Path, current_summary_path: Path) -> None:
    if not baseline_summary_path.exists() or not current_summary_path.exists():
        return
    base_df = pd.read_csv(baseline_summary_path, encoding="utf-8-sig")
    cur_df = pd.read_csv(current_summary_path, encoding="utf-8-sig")
    merged = pd.merge(base_df, cur_df, on=["language", "technique_id"], suffixes=("_base", "_cur"))
    if merged.empty:
        return

    rows = []
    for _, r in merged.iterrows():
        acc_b, acc_c = float(r["accuracy_percent_base"]), float(r["accuracy_percent_cur"])
        tok_b, tok_c = float(r["avg_thinking_tokens_base"]), float(r["avg_thinking_tokens_cur"])
        fin_b, fin_c = float(r["natural_finish_rate_pct_base"]), float(r["natural_finish_rate_pct_cur"])
        tok_pct = ((tok_c - tok_b) / tok_b * 100.0) if tok_b > 0 else 0.0
        rows.append({
            "Lang": r["language"],
            "Technique": r["technique_id"],
            "Base Acc": f"{acc_b:.1f}%",
            "Eval Acc": f"{acc_c:.1f}%",
            "Acc Delta": f"{acc_c - acc_b:+.1f}%",
            "Base Tok": f"{tok_b:.1f}",
            "Eval Tok": f"{tok_c:.1f}",
            "Tok Delta": f"{tok_pct:+.1f}%",
            "Base Fin": f"{fin_b:.1f}%",
            "Eval Fin": f"{fin_c:.1f}%",
        })
    print("\n" + "=" * 105)
    print("DELTA vs. BASELINE SUMMARY")
    print("=" * 105)
    print(pd.DataFrame(rows).to_string(index=False))
    print("=" * 105)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL, help="Local path or HF repo ID for base model")
    parser.add_argument("--lora-dir", default=None, help="Optional LoRA adapter directory (omit for baseline)")
    parser.add_argument("--dataset-csv", default=DEFAULT_DATASET_CSV, help="Paired Hindi/English test CSV")
    parser.add_argument("--output", default=None, help="Output detailed results CSV")
    parser.add_argument("--summary", default=None, help="Output summary CSV")
    parser.add_argument("--baseline-summary", default="results/baseline_summary.csv", help="Optional baseline summary CSV for delta printout")
    parser.add_argument("--languages", default="hi,en", help="Comma-separated languages: hi,en")
    parser.add_argument("--techniques", default="answer_trigger,answer_trigger_forced,native")
    parser.add_argument("--max-new-tokens", type=int, default=800, help="Thinking token budget cap")
    parser.add_argument("--answer-max-new-tokens", type=int, default=24, help="Phase-2 greedy answer budget (default: 24)")
    parser.add_argument("--max-questions", type=int, default=200, help="Number of test questions (0 = all 1,319)")
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--overwrite", action="store_true", help="Back up existing CSV and start fresh")
    parser.add_argument("--summarize-only", action="store_true", help="Recompute summary without GPU")
    args = parser.parse_args()

    tag = Path(args.lora_dir).name if args.lora_dir else "baseline"
    output_path = Path(args.output or f"results/{tag}_results.csv")
    summary_path = Path(args.summary or f"results/{tag}_summary.csv")
    baseline_summary_path = Path(args.baseline_summary)

    if args.summarize_only:
        write_summary(output_path, summary_path, print_table=True)
        if args.lora_dir:
            print_delta_vs_baseline(baseline_summary_path, summary_path)
        return

    questions = prepare_paired_hi_en_dataset(Path(args.dataset_csv), sample_size=args.max_questions)
    langs = [x.strip() for x in args.languages.split(",") if x.strip() in {"hi", "en"}]
    techs = [x.strip() for x in args.techniques.split(",") if x.strip() in TECHNIQUES]

    completed: set[str] = set()
    if output_path.exists() and args.overwrite:
        ts = time.strftime("%Y%m%d_%H%M%S")
        bak = output_path.with_name(f"{output_path.stem}_backup_{ts}{output_path.suffix}")
        output_path.rename(bak)
        print(f"Backed up previous results to: {bak}")
    elif output_path.exists():
        with output_path.open("r", newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                if (row.get("run_status") or "").strip().lower() == "ok":
                    completed.add(str(row.get("row_key", "")))
        print(f"Auto-resume active: {len(completed)} completed rows will be skipped.")

    runner = ReasoningEvaluator(
        base_model_id=args.base_model,
        lora_dir=args.lora_dir,
        max_new_tokens=args.max_new_tokens,
        answer_max_new_tokens=args.answer_max_new_tokens,
        gpu_id=args.gpu_id,
    )

    total = len(questions) * len(langs) * len(techs)
    progress = 0

    try:
        for q_idx, q_row in enumerate(questions):
            qid = q_row["question_id"]
            new_rows = 0
            for lang_code in langs:
                lang_name = "Hindi" if lang_code == "hi" else "English"
                q_text = q_row["question_hi"] if lang_code == "hi" else q_row["question_en"]
                cached_e11_gen: Generation | None = None

                for t_idx, tech_id in enumerate(techs):
                    progress += 1
                    row_key = f"{qid}__{lang_code}__{tech_id}__b{args.max_new_tokens}"
                    if row_key in completed:
                        continue

                    print(f"[{progress}/{total}] [{tag}] {qid} | {lang_name} ({lang_code}) | {TECHNIQUES[tech_id]}")
                    # Same seed for E11 and E12 so Phase-1 caching is apples-to-apples
                    row_seed = args.seed + q_idx * 1000 + (0 if tech_id in {"answer_trigger", "answer_trigger_forced"} else 100)
                    t0 = time.perf_counter()
                    prompt = build_prompt(tech_id, q_text, lang_code)

                    try:
                        if tech_id == "native":
                            gen = runner.generate_single_call(prompt, row_seed)
                        elif tech_id == "answer_trigger":
                            gen = runner.generate_two_phase_trigger(
                                prompt, row_seed, lang_code, force_close_on_limit=False
                            )
                            if gen.thinking_stop_reason == "natural_think_end":
                                cached_e11_gen = gen
                        else:
                            if cached_e11_gen is not None:
                                gen = cached_e11_gen
                            else:
                                gen = runner.generate_two_phase_trigger(
                                    prompt, row_seed, lang_code, force_close_on_limit=True
                                )

                        allow_fallback = (
                            tech_id == "answer_trigger_forced"
                            or (tech_id == "answer_trigger" and gen.thinking_stop_reason == "natural_think_end")
                        )
                        pred_raw, pred_style, pred_norm = extract_answer(
                            gen.final, gen.thinking, allow_thinking_fallback=allow_fallback
                        )
                        gold_norm = q_row["gold_answer_normalized"]
                        is_corr = bool(gold_norm and pred_norm and (gold_norm == pred_norm))
                        script_ratio = compute_target_script_ratio(gen.thinking, lang_code)

                        result: dict[str, Any] = {
                            "row_key": row_key,
                            "question_id": qid,
                            "source_row_index": q_row["source_row_index"],
                            "language": lang_code,
                            "language_name": lang_name,
                            "technique_id": tech_id,
                            "technique_name": TECHNIQUES[tech_id],
                            "model": runner.model_label,
                            "model_dtype": DEFAULT_DTYPE_NAME,
                            "device": str(runner.device),
                            "gpu_name": runner.gpu_name,
                            "max_new_tokens": args.max_new_tokens,
                            "answer_max_new_tokens": args.answer_max_new_tokens,
                            "question_text": q_text,
                            "gold_answer_raw": q_row["gold_answer_raw"],
                            "gold_answer_normalized": gold_norm,
                            "prompt_text": prompt,
                            "raw_model_output": gen.raw,
                            "thinking_text": gen.thinking,
                            "final_response": gen.final,
                            "answer_trigger_text": gen.answer_trigger_text,
                            "answer_trigger_injected": gen.answer_trigger_injected,
                            "thinking_stop_reason": gen.thinking_stop_reason,
                            "answer_generation_status": gen.answer_generation_status,
                            "thinking_timing_scope": gen.thinking_timing_scope,
                            "extracted_answer_raw": pred_raw,
                            "predicted_numeral_system": pred_style,
                            "predicted_answer_normalized": pred_norm,
                            "is_correct": is_corr,
                            "answer_extraction_status": (
                                "thinking_truncated_no_answer"
                                if gen.answer_generation_status == "skipped_thinking_truncated"
                                else ("parsed_numeric" if pred_norm else "unparsed")
                            ),
                            "target_script_ratio_pct": script_ratio,
                            "input_tokens": gen.input_tokens,
                            "output_tokens": gen.output_tokens,
                            "thinking_tokens": gen.thinking_tokens,
                            "final_tokens": gen.final_tokens,
                            "thinking_generation_time_seconds": round(gen.thinking_generation_time_seconds, 4),
                            "answer_generation_time_seconds": round(gen.answer_generation_time_seconds, 4),
                            "model_generation_time_seconds": round(gen.latency_seconds, 4),
                            "technique_inference_time_seconds": round(time.perf_counter() - t0, 4),
                            "run_status": "ok",
                            "error_message": "",
                        }
                    except Exception as exc:
                        print(f"  ERROR: {type(exc).__name__}: {exc}")
                        result = {k: "" for k in CSV_FIELDS}
                        result.update({
                            "row_key": row_key,
                            "question_id": qid,
                            "language": lang_code,
                            "language_name": lang_name,
                            "technique_id": tech_id,
                            "technique_name": TECHNIQUES[tech_id],
                            "model": runner.model_label,
                            "run_status": "error",
                            "error_message": f"{type(exc).__name__}: {exc}",
                        })

                    append_csv(output_path, result)
                    new_rows += 1

            if new_rows > 0:
                write_summary(output_path, summary_path, print_table=False)

    except KeyboardInterrupt:
        print("\nInterrupted by user (Ctrl+C). Saving latest summary...")
    finally:
        write_summary(output_path, summary_path, print_table=True)
        if args.lora_dir:
            print_delta_vs_baseline(baseline_summary_path, summary_path)
        print(f"Detailed Results CSV: {output_path.resolve()}")
        print(f"Summary CSV: {summary_path.resolve()}")


if __name__ == "__main__":
    main()
