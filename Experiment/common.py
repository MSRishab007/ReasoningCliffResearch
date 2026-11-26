#!/usr/bin/env python3
"""Shared utilities for dataset preparation, answer extraction, Gemma-4 LoRA targeting,
and summary aggregation across evaluation, SFT, GRPO RL, and reporting scripts.
"""
from __future__ import annotations

import csv
import random
import re
import statistics
import unicodedata
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from datasets import load_dataset

# Default paths (override via CLI arguments in any script)
DEFAULT_BASE_MODEL = r"C:\Users\admin\Documents\AgenticAI-project\local_models\gemma-4-E2B-it"
DEFAULT_SFT_LORA_DIR = r"C:\Users\admin\Documents\AgenticAI-project\local_models\gemma-4-E2B-it-sft-compressed-lora"
DEFAULT_GRPO_LORA_DIR = r"C:\Users\admin\Documents\AgenticAI-project\local_models\gemma-4-E2B-it-grpo-hi-lora"
DEFAULT_DATASET_CSV = "data/gsm8k_hi_en_paired.csv"
DEFAULT_DTYPE_NAME = "4-bit NF4 weights / BF16 compute"

# Holdout protocol: strictly reserved for evaluation, never used in SFT/GRPO training
TEST_HOLDOUT_SEED = 42
TEST_HOLDOUT_SIZE = 200

TECHNIQUES = {
    "answer_trigger": "E11_Question_Only_Natural_Answer_Trigger",
    "answer_trigger_forced": "E12_Question_Only_Forced_Closure_Control",
    "native": "E3_Baseline_Native_Thinking",
}

CSV_FIELDS = [
    "row_key",
    "question_id",
    "source_row_index",
    "language",
    "language_name",
    "technique_id",
    "technique_name",
    "model",
    "model_dtype",
    "device",
    "gpu_name",
    "max_new_tokens",
    "answer_max_new_tokens",
    "question_text",
    "gold_answer_raw",
    "gold_answer_normalized",
    "prompt_text",
    "raw_model_output",
    "thinking_text",
    "final_response",
    "answer_trigger_text",
    "answer_trigger_injected",
    "thinking_stop_reason",
    "answer_generation_status",
    "thinking_timing_scope",
    "extracted_answer_raw",
    "predicted_numeral_system",
    "predicted_answer_normalized",
    "is_correct",
    "answer_extraction_status",
    "target_script_ratio_pct",
    "input_tokens",
    "output_tokens",
    "thinking_tokens",
    "final_tokens",
    "thinking_generation_time_seconds",
    "answer_generation_time_seconds",
    "model_generation_time_seconds",
    "technique_inference_time_seconds",
    "run_status",
    "error_message",
]

DEVANAGARI_DIGITS = "०१२३४५६७८९"
ASCII_DIGITS = "0123456789"
DIGIT_TRANSLATION = str.maketrans(DEVANAGARI_DIGITS, ASCII_DIGITS)
NUMERIC_PATTERN = re.compile(
    r"(?<![\w])[-+]?(?:[0-9०-९]{1,3}(?:,[0-9०-९]{2,3})+|[0-9०-९]+)(?:\.[0-9०-९]+)?(?:/[0-9०-९]+)?%?"
)


def normalize_digits(text: str) -> str:
    return unicodedata.normalize("NFC", str(text or "")).translate(DIGIT_TRANSLATION)


def canonicalize_number(raw_number: str) -> str:
    value = normalize_digits(raw_number).strip().replace(",", "")
    is_percent = value.endswith("%")
    if is_percent:
        value = value[:-1]
    try:
        if "/" in value:
            num, den = value.split("/", 1)
            number = Fraction(Decimal(num)) / Fraction(Decimal(den))
            dec = Decimal(number.numerator) / Decimal(number.denominator)
        else:
            dec = Decimal(value)
        if not dec.is_finite():
            return ""
        norm = format(dec.normalize(), "f")
        if "." in norm:
            norm = norm.rstrip("0").rstrip(".")
        if norm in {"-0", "+0", ""}:
            norm = "0"
        return norm + ("%" if is_percent else "")
    except (InvalidOperation, ValueError, ZeroDivisionError):
        return ""


def classify_numeral_system(text: str) -> str:
    text = str(text or "")
    has_dev = bool(re.search(r"[०-९]", text))
    has_asc = bool(re.search(r"[0-9]", text))
    if has_dev and has_asc:
        return "Mixed"
    if has_dev:
        return "Devanagari"
    if has_asc:
        return "Hindu-Arabic"
    if re.search(r"[\u0900-\u097F]", text):
        return "Hindi-word-based"
    return "Other-text" if text.strip() else "Unparsed"


def compute_target_script_ratio(thinking_text: str, lang_code: str) -> float:
    """Percentage of alphabetic characters in the thinking trace matching the target script."""
    text = str(thinking_text or "")
    dev_chars = len(re.findall(r"[\u0900-\u0965\u0970-\u097F]", text))
    lat_chars = len(re.findall(r"[A-Za-z]", text))
    total = dev_chars + lat_chars
    if total == 0:
        return 0.0
    target = dev_chars if lang_code == "hi" else lat_chars
    return round((target / total) * 100.0, 2)


def extract_gold_from_solution(orig_sol: str, hi_sol: str) -> tuple[str, str]:
    """Return (gold_raw, gold_normalized) from GSM8K English/Hindi reference solutions."""
    for sol in (orig_sol, hi_sol):
        if not sol:
            continue
        seg = str(sol).split("####")[-1].strip() if "####" in str(sol) else str(sol).strip()
        matches = NUMERIC_PATTERN.findall(normalize_digits(seg))
        if matches:
            raw = matches[-1].strip()
            return raw, canonicalize_number(raw)
    return "", ""


def split_thinking_and_final(completion_text: str) -> tuple[str, str, bool]:
    """Return (thinking_text, final_text, closed_naturally) for Gemma 4 or Qwen/R1."""
    raw = str(completion_text or "")
    gemma_close = re.search(r"<channel\|>", raw)
    if gemma_close:
        thinking = re.sub(r"^\s*<\|channel>thought\s*", "", raw[:gemma_close.start()], flags=re.I)
        final = raw[gemma_close.end():]
        return thinking.strip(), final.strip(), True

    think_close = re.search(r"</(?:think|thinking)>", raw, flags=re.I)
    if think_close:
        thinking = re.sub(r"^\s*<(?:think|thinking)>\s*", "", raw[:think_close.start()], flags=re.I)
        final = raw[think_close.end():]
        return thinking.strip(), final.strip(), True

    cleaned = re.sub(r"^\s*(?:<\|channel>thought|<(?:think|thinking)>)\s*", "", raw, flags=re.I)
    return cleaned.strip(), "", False


def extract_from_thinking_conclusion(thinking_text: str) -> tuple[str, str, str]:
    """Extract the final concluded number from the tail of a thinking trace."""
    text = str(thinking_text or "").strip()
    if not text or text.lower() == "nan":
        return "", "Unparsed", ""

    tail = text[-450:]
    conclusion_patterns = [
        r"\\boxed\s*\{([^{}]+)\}",
        r"(?:final\s+answer|the\s+answer|answer|result|profit|total|अंतिम\s*उत्तर|उत्तर|अतः|कुल)\s*(?:is|है|=|:)?\s*\$?\s*([-+]?(?:[0-9०-९]{1,3}(?:,[0-9०-९]{2,3})+|[0-9०-९]+)(?:\.[0-9०-९]+)?)",
        r"=\s*\$?\s*([-+]?(?:[0-9०-९]{1,3}(?:,[0-9०-९]{2,3})+|[0-9०-९]+)(?:\.[0-9०-९]+)?)\s*(?:[a-zA-Z\u0900-\u097F]*)\s*[.)\n]",
    ]
    for pat in conclusion_patterns:
        matches = list(re.finditer(pat, tail, flags=re.I))
        if matches:
            for m in reversed(matches):
                raw = m.group(1).strip()
                norm = canonicalize_number(raw)
                if norm and not norm.endswith("%"):
                    return raw, classify_numeral_system(raw), norm

    cleaned_tail = re.sub(r"(?:^|\n)\s*\d+\.\s*\*\*", "\n**", tail)
    all_matches = list(NUMERIC_PATTERN.finditer(cleaned_tail))
    for m in reversed(all_matches):
        raw = m.group(0).strip()
        if not raw.endswith("%"):
            return raw, classify_numeral_system(raw), canonicalize_number(raw)

    if all_matches:
        raw = all_matches[-1].group(0).strip()
        return raw, classify_numeral_system(raw), canonicalize_number(raw)
    return "", "Unparsed", ""


def extract_answer(
    final_response: str,
    thinking_text: str = "",
    allow_thinking_fallback: bool = False,
) -> tuple[str, str, str]:
    """Unified, accurate answer extractor that handles \\boxed{}, explicit cues,
    and optional thinking-conclusion fallback (eliminating post-hoc fix scripts).
    """
    text = str(final_response or "").strip()
    if text and text.lower() != "nan":
        # 1. Explicit \boxed{...} (including pre-filled \boxed{ closed by })
        boxed = list(re.finditer(r"\\boxed\s*\{([^{}]+)\}", text, flags=re.I))
        if boxed:
            raw = boxed[-1].group(1).strip()
            norm = canonicalize_number(raw)
            if norm:
                return raw, classify_numeral_system(raw), norm

        # 2. Explicit Answer / Final Answer / अंतिम उत्तर marker
        marker = re.compile(
            r"(?:final\s+answer|answer|अंतिम\s*उत्तर|उत्तर)\s*(?:\([^)]*\))?\s*(?:is|है|:|=)?\s*|####\s*",
            flags=re.I,
        )
        found = list(marker.finditer(text))
        suffix = text[found[-1].end():] if found else text
        matches = list(NUMERIC_PATTERN.finditer(suffix))
        if matches:
            # If marker was found right before a short numeric reply, take first number unless '=' is present
            if found and len(suffix) <= 40 and "=" not in suffix:
                raw = matches[0].group(0).strip()
            else:
                raw = matches[-1].group(0).strip()
            norm = canonicalize_number(raw)
            if norm:
                return raw, classify_numeral_system(raw), norm

    if allow_thinking_fallback and thinking_text:
        return extract_from_thinking_conclusion(thinking_text)

    return "", "Unparsed", ""


def prepare_paired_hi_en_dataset(
    csv_path: Path,
    sample_size: int = TEST_HOLDOUT_SIZE,
    seed: int = TEST_HOLDOUT_SEED,
) -> list[dict[str, Any]]:
    """Load or build a reproducible paired Hindi + English GSM8K dataset.
    When sample_size <= 0, includes ALL 1,319 test questions.
    """
    if csv_path.exists() and csv_path.stat().st_size > 0:
        with csv_path.open("r", newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        if rows and (sample_size <= 0 or len(rows) >= sample_size):
            selected = rows[:sample_size] if sample_size > 0 else rows
            print(f"Loaded {len(selected)} paired Hindi/English questions from {csv_path}")
            return selected

    ds = load_dataset("sarvamai/gsm8k-indic", "hi", split="test")
    total_len = len(ds)

    if sample_size <= 0 or sample_size >= total_len:
        indices = list(range(total_len))
        print(f"Preparing ALL {len(indices)} paired Hindi + English GSM8K questions from sarvamai/gsm8k-indic...")
    else:
        rng = random.Random(seed)
        indices = sorted(rng.sample(range(total_len), sample_size))
        print(f"Preparing {len(indices)} paired Hindi + English GSM8K questions (seed={seed})...")

    rows: list[dict[str, Any]] = []
    for idx in indices:
        item = ds[idx]
        gold_raw, gold_norm = extract_gold_from_solution(
            item.get("original_answer", ""), item.get("answer", "")
        )
        rows.append({
            "question_id": f"SARVAM_GSM8K_{idx:04d}",
            "source_row_index": idx,
            "question_hi": str(item["question"]).strip(),
            "question_en": str(item.get("original_question", "")).strip(),
            "gold_answer_raw": gold_raw,
            "gold_answer_normalized": gold_norm,
        })

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} paired Hindi/English questions to {csv_path}")
    return rows


def resolve_lora_leaf_modules(model: torch.nn.Module) -> list[str]:
    """Find inner Linear4bit / nn.Linear leaf modules inside Gemma4ClippableLinear wrappers,
    skipping multimodal vision and audio towers.
    """
    proj_keywords = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    leaf_modules: list[str] = []
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear) or module.__class__.__name__ in {"Linear4bit", "Linear8bitLt"}:
            if any(kw in name for kw in proj_keywords) and "vision" not in name and "audio" not in name:
                leaf_modules.append(name)
    if not leaf_modules:
        raise RuntimeError("Could not find any Linear/Linear4bit projection layers for LoRA.")
    return leaf_modules


def compute_summary_df(df: pd.DataFrame) -> pd.DataFrame:
    """Compute standardized language + technique metrics from a results DataFrame."""
    if df.empty:
        return pd.DataFrame()
    work = df.copy()
    if "run_status" in work.columns:
        work = work[work["run_status"].astype(str).str.lower() == "ok"].copy()
    if work.empty:
        return pd.DataFrame()

    work["is_correct_num"] = work["is_correct"].map(
        {True: 1.0, False: 0.0, "True": 1.0, "False": 0.0, 1: 1.0, 0: 0.0}
    ).fillna(0.0)

    for col in [
        "thinking_tokens",
        "output_tokens",
        "final_tokens",
        "target_script_ratio_pct",
        "technique_inference_time_seconds",
    ]:
        if col not in work.columns:
            work[col] = 0.0
        work[col] = pd.to_numeric(work[col], errors="coerce").fillna(0.0)

    bloat_map: dict[tuple[str, str], float] = {}
    for tech_id, tech_df in work.groupby("technique_id"):
        en_df = tech_df[tech_df["language"] == "en"].drop_duplicates("question_id").set_index("question_id")
        hi_df = tech_df[tech_df["language"] == "hi"].drop_duplicates("question_id").set_index("question_id")
        common_q = en_df.index.intersection(hi_df.index)
        ratios = []
        for qid in common_q:
            en_tok = float(en_df.loc[qid, "thinking_tokens"])
            hi_tok = float(hi_df.loc[qid, "thinking_tokens"])
            if en_tok > 0 and hi_tok > 0:
                ratios.append(hi_tok / en_tok)
        bloat_map[("en", str(tech_id))] = 1.0
        bloat_map[("hi", str(tech_id))] = round(statistics.mean(ratios), 2) if ratios else 1.0

    summary = (
        work.groupby(["language", "language_name", "technique_id", "technique_name"], dropna=False)
        .agg(
            questions_run=("question_id", "count"),
            accuracy_percent=("is_correct_num", lambda s: round(float(s.mean() * 100.0), 2)),
            avg_thinking_tokens=("thinking_tokens", lambda s: round(float(s.mean()), 1)),
            avg_output_tokens=("output_tokens", lambda s: round(float(s.mean()), 1)),
            avg_target_script_ratio_pct=("target_script_ratio_pct", lambda s: round(float(s.mean()), 1)),
            natural_think_completions=(
                "thinking_stop_reason",
                lambda s: int(s.astype(str).str.contains("natural_think_end", regex=False).sum()),
            ),
            thinking_truncations=(
                "thinking_stop_reason",
                lambda s: int(s.astype(str).str.contains("max_new_tokens", regex=False).sum()),
            ),
            avg_total_time_sec=("technique_inference_time_seconds", lambda s: round(float(s.mean()), 2)),
        )
        .reset_index()
    )
    summary["natural_finish_rate_pct"] = (
        (summary["natural_think_completions"] / summary["questions_run"].clip(lower=1)) * 100.0
    ).round(2)
    summary["token_bloat_vs_en"] = summary.apply(
        lambda r: bloat_map.get((str(r["language"]), str(r["technique_id"])), 1.0), axis=1
    )
    return summary


def write_summary(results_path: Path, summary_path: Path, print_table: bool = False) -> pd.DataFrame:
    if not results_path.exists() or results_path.stat().st_size == 0:
        return pd.DataFrame()
    df = pd.read_csv(results_path, encoding="utf-8-sig", low_memory=False)
    summary = compute_summary_df(df)
    if summary.empty:
        return summary
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    if print_table:
        cols = [
            "language",
            "technique_id",
            "questions_run",
            "accuracy_percent",
            "natural_finish_rate_pct",
            "avg_thinking_tokens",
            "token_bloat_vs_en",
            "avg_total_time_sec",
        ]
        print("\n" + "=" * 98)
        print("EVALUATION SUMMARY (E11, E12, E3)")
        print("=" * 98)
        print(summary[cols].to_string(index=False))
        print("=" * 98)
    return summary
