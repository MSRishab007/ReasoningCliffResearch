#!/usr/bin/env python3
"""Generate an interactive HTML report and dashboard from experiment results and summary CSVs.

Supports both:
1. Gemma-4-E2B-it (`results/gemma4_e2b_nf4_bf16_gsm8k_hi_results_v2.csv`)
2. Qwen3-4B (`results/qwen3_4b_nf4_bf16_gsm8k_hi_results_v2.csv`)
3. Any custom `--results` and `--summary` CSV paths.

If the summary CSV does not exist yet or is out of date, this script automatically
computes the summary metrics directly from the detailed results CSV before building
the interactive HTML report.
"""
from __future__ import annotations

import argparse
import csv
import html
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

DEFAULT_CANDIDATE_RESULTS = [
    "C:/Users/admin/Documents/AgenticAI-project/Github/ReasoningCliffResearch/Experiment/results/qwen3_4b_nf4_bf16_gsm8k_hi_results_v2.csv",
    "results/qwen3_4b_nf4_bf16_gsm8k_hi_results_v2.csv",
]
DEFAULT_OUTPUT_HTML = "results/reasoning_experiments_report.html"

# Detailed metadata and brief explanations for all 12 techniques (E1 - E12)
TECHNIQUE_METADATA: dict[str, dict[str, str]] = {
    "question_only": {
        "code": "E1",
        "title": "Question-Only Native Thinking",
        "category": "Baseline Thinking",
        "thinking_mode": "Enabled (1-Stage)",
        "calls_per_question": "1 call",
        "brief": (
            "Passes only the raw Hindi math word problem to the model with native thinking "
            "mode enabled and no extra system instructions or formatting wrappers. Measures "
            "the model's unprompted default reasoning and script behavior."
        ),
    },
    "direct": {
        "code": "E2",
        "title": "Direct Prompting (No Thinking)",
        "category": "Non-Thinking Baseline",
        "thinking_mode": "Disabled (/no_think)",
        "calls_per_question": "1 call",
        "brief": (
            "Disables internal thinking tokens and instructs the model in Hindi to solve the "
            "problem and state the final answer directly. Serves as the minimum-token, "
            "minimum-latency baseline."
        ),
    },
    "native": {
        "code": "E3",
        "title": "Native Thinking with Instruction",
        "category": "Baseline Thinking",
        "thinking_mode": "Enabled (1-Stage)",
        "calls_per_question": "1 call",
        "brief": (
            "Enables native thinking mode alongside a concise Hindi instruction asking the "
            "model to answer the question and clearly write the final answer."
        ),
    },
    "cot": {
        "code": "E4",
        "title": "Explicit Chain-of-Thought (CoT)",
        "category": "Structured Prompting",
        "thinking_mode": "Enabled (1-Stage)",
        "calls_per_question": "1 call",
        "brief": (
            "Instructs the model in Hindi to carefully solve the problem step-by-step, "
            "show all required mathematical steps, and provide the final response in Hindi."
        ),
    },
    "structured": {
        "code": "E5",
        "title": "5-Step Structured CoT",
        "category": "Structured Prompting",
        "thinking_mode": "Enabled (1-Stage)",
        "calls_per_question": "1 call",
        "brief": (
            "Enforces a rigid 5-part Hindi reasoning template: (1) Given information, "
            "(2) Target unknown, (3) Formula/method selection, (4) Step-by-step calculation, "
            "and (5) Final answer with units."
        ),
    },
    "english_pivot": {
        "code": "E6",
        "title": "English-Pivot CoT",
        "category": "Cross-Lingual Pivot",
        "thinking_mode": "Enabled (1-Stage)",
        "calls_per_question": "1 call",
        "brief": (
            "Instructs the model to internally translate the Hindi problem into English, "
            "perform the mathematical reasoning in English (bypassing Indic subword token "
            "bloat), and output the final answer in Hindi."
        ),
    },
    "plan_solve": {
        "code": "E7",
        "title": "Plan-and-Solve (2-Call Sequential)",
        "category": "Multi-Call Decomposition",
        "thinking_mode": "Enabled (2-Stage)",
        "calls_per_question": "2 sequential calls",
        "brief": (
            "Decouples planning from calculation: Call 1 drafts a concise step-by-step "
            "mathematical plan without computing the final answer; Call 2 executes and "
            "verifies the calculations following that plan."
        ),
    },
    "self_consistency": {
        "code": "E8",
        "title": "Self-Consistency (N=5 Majority Vote)",
        "category": "Ensemble / Scaling",
        "thinking_mode": "Enabled (5 Parallel Rollouts)",
        "calls_per_question": "5 calls",
        "brief": (
            "Samples 5 independent Chain-of-Thought rollouts using distinct random seeds "
            "and selects the final canonical numeric answer via majority voting."
        ),
    },
    "mspr": {
        "code": "E9",
        "title": "Multi-Strategy Parallel Reasoning (MSPR)",
        "category": "Ensemble / Scaling",
        "thinking_mode": "Enabled (4 Strategy Rollouts)",
        "calls_per_question": "4 calls",
        "brief": (
            "Solves the same problem across 4 distinct mathematical personas—Arithmetic, "
            "Algebraic Equation, Sub-problem Decomposition, and Independent Alternative—then "
            "aggregates the final answer by majority vote."
        ),
    },
    "mspr_verifier": {
        "code": "E10",
        "title": "MSPR + LLM Verifier",
        "category": "Ensemble + Verification",
        "thinking_mode": "Enabled (4 Candidates + 1 Judge)",
        "calls_per_question": "5 calls",
        "brief": (
            "Generates the 4 MSPR strategy candidates and passes all 4 reasoning traces to a "
            "5th Verifier call that scores each solution (0 to 2) for mathematical validity "
            "and selects the best candidate."
        ),
    },
    "answer_trigger": {
        "code": "E11",
        "title": "Natural Answer-Trigger (Strict 2-Phase)",
        "category": "Two-Phase Budget Control",
        "thinking_mode": "Isolated Phase 1 -> Phase 2",
        "calls_per_question": "Up to 2 calls",
        "brief": (
            "Isolates thinking generation up to the natural closing delimiter (</think> or "
            "<channel|>). Only proceeds to the answer phase if thinking finishes naturally "
            "within the token budget; otherwise records budget truncation."
        ),
    },
    "answer_trigger_forced": {
        "code": "E12",
        "title": "Forced Thinking Closure Control",
        "category": "Two-Phase Budget Control",
        "thinking_mode": "Forced Closure on Budget Cap",
        "calls_per_question": "2 calls",
        "brief": (
            "Two-phase control for E11: if the model exhausts its thinking token budget "
            "without emitting a closing tag, explicitly injects the closing tag (</think> or "
            "<channel|>) and forces immediate final-answer extraction."
        ),
    },
}


def compute_summary_from_results(df: pd.DataFrame) -> pd.DataFrame:
    """Compute technique-level summary dataframe directly from detailed results."""
    if df.empty:
        return pd.DataFrame()

    work = df.copy()
    work["is_correct_num"] = work["is_correct"].map(
        {True: 1.0, False: 0.0, "True": 1.0, "False": 0.0, 1: 1.0, 0: 0.0}
    )

    numeric_cols = [
        "input_tokens",
        "output_tokens",
        "thinking_tokens",
        "final_tokens",
        "latency_seconds",
        "model_generation_time_seconds",
        "candidate_generation_time_seconds",
        "verifier_generation_time_seconds",
        "technique_inference_time_seconds",
        "thinking_generation_time_seconds",
        "answer_generation_time_seconds",
    ]
    for col in numeric_cols:
        if col not in work.columns:
            work[col] = pd.NA
        work[col] = pd.to_numeric(work[col], errors="coerce")

    work["model_generation_time_seconds"] = work["model_generation_time_seconds"].fillna(
        work["latency_seconds"]
    )

    summary = (
        work.groupby(["model", "technique_id", "technique_name"], dropna=False)
        .agg(
            questions_run=("question_id", "count"),
            ok_runs=(
                "run_status",
                lambda s: int(
                    s.astype(str).str.lower().isin({"ok", "success", "completed"}).sum()
                ),
            ),
            error_runs=(
                "run_status",
                lambda s: int((s.astype(str).str.lower() == "error").sum()),
            ),
            accuracy=("is_correct_num", "mean"),
            avg_latency_seconds=("model_generation_time_seconds", "mean"),
            avg_model_generation_time_seconds=("model_generation_time_seconds", "mean"),
            total_model_generation_time_seconds=("model_generation_time_seconds", "sum"),
            total_candidate_generation_time_seconds=(
                "candidate_generation_time_seconds",
                "sum",
            ),
            total_verifier_generation_time_seconds=(
                "verifier_generation_time_seconds",
                "sum",
            ),
            avg_technique_inference_time_seconds=(
                "technique_inference_time_seconds",
                "mean",
            ),
            total_technique_inference_time_seconds=(
                "technique_inference_time_seconds",
                "sum",
            ),
            median_technique_inference_time_seconds=(
                "technique_inference_time_seconds",
                "median",
            ),
            max_technique_inference_time_seconds=(
                "technique_inference_time_seconds",
                "max",
            ),
            avg_input_tokens=("input_tokens", "mean"),
            avg_output_tokens=("output_tokens", "mean"),
            avg_thinking_tokens=("thinking_tokens", "mean"),
            avg_final_tokens=("final_tokens", "mean"),
            avg_thinking_generation_time_seconds=(
                "thinking_generation_time_seconds",
                "mean",
            ),
            total_thinking_generation_time_seconds=(
                "thinking_generation_time_seconds",
                "sum",
            ),
            avg_answer_generation_time_seconds=(
                "answer_generation_time_seconds",
                "mean",
            ),
            total_answer_generation_time_seconds=(
                "answer_generation_time_seconds",
                "sum",
            ),
            forced_thinking_closures=(
                "answer_trigger_injected",
                lambda s: int((s.astype(str).str.lower() == "true").sum()),
            ),
            natural_think_completions=(
                "thinking_stop_reason",
                lambda s: int(
                    s.astype(str)
                    .str.contains("natural_think_end|think_end_present", regex=True)
                    .sum()
                ),
            ),
            thinking_truncations=(
                "thinking_stop_reason",
                lambda s: int(
                    s.astype(str).str.contains("max_new_tokens", regex=False).sum()
                ),
            ),
            skipped_answer_phases=(
                "answer_generation_status",
                lambda s: int(s.astype(str).str.contains("skipped_", regex=False).sum()),
            ),
            devanagari_outputs=(
                "predicted_numeral_system",
                lambda s: int((s == "Devanagari").sum()),
            ),
            hindu_arabic_outputs=(
                "predicted_numeral_system",
                lambda s: int((s == "Hindu-Arabic").sum()),
            ),
            mixed_outputs=(
                "predicted_numeral_system",
                lambda s: int((s == "Mixed").sum()),
            ),
            unparsed_outputs=(
                "predicted_numeral_system",
                lambda s: int((s == "Unparsed").sum()),
            ),
        )
        .reset_index()
    )
    summary["accuracy_percent"] = (summary["accuracy"].fillna(0.0) * 100.0).round(2)
    return summary


def resolve_input_files(
    results_arg: str | None, summary_arg: str | None
) -> tuple[Path | None, Path | None]:
    """Locate the best available results and summary CSV files."""
    results_path = Path(results_arg) if results_arg else None
    summary_path = Path(summary_arg) if summary_arg else None

    if results_path is None:
        for candidate in DEFAULT_CANDIDATE_RESULTS:
            p = Path(candidate)
            if p.exists() and p.stat().st_size > 0:
                results_path = p
                break
        if results_path is None and Path("results").exists():
            found = sorted(
                Path("results").glob("*results*.csv"),
                key=lambda x: x.stat().st_mtime,
                reverse=True,
            )
            if found:
                results_path = found[0]

    if summary_path is None and results_path is not None:
        inferred = Path(str(results_path).replace("_results_", "_summary_by_technique_"))
        if inferred != results_path:
            summary_path = inferred
        else:
            summary_path = results_path.with_name(f"{results_path.stem}_summary.csv")

    return results_path, summary_path


def safe_float(val: Any, default: float = 0.0) -> float:
    try:
        if pd.isna(val) or val == "":
            return default
        return float(val)
    except (TypeError, ValueError):
        return default


def safe_int(val: Any, default: int = 0) -> int:
    try:
        if pd.isna(val) or val == "":
            return default
        return int(float(val))
    except (TypeError, ValueError):
        return default


def build_html_report(
    results_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    results_path: Path | None,
    summary_path: Path | None,
) -> str:
    """Build a standalone, interactive HTML dashboard explaining all techniques and metrics."""
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Sort techniques in canonical E1..E12 order
    order_map = {k: idx for idx, k in enumerate(TECHNIQUE_METADATA.keys())}
    if not summary_df.empty and "technique_id" in summary_df.columns:
        summary_df = summary_df.copy()
        summary_df["_order"] = summary_df["technique_id"].map(lambda x: order_map.get(str(x), 999))
        summary_df = summary_df.sort_values(["_order", "technique_id"]).drop(columns=["_order"])

    # Extract hardware / run metadata from results_df if available
    model_name = "Not yet run (Template / Summary View)"
    gpu_name = "CUDA GPU"
    dtype_str = "4-bit NF4 / BF16"
    max_tokens_cfg = "1024"
    total_rows = len(results_df)
    unique_questions = int(results_df["question_id"].nunique()) if not results_df.empty and "question_id" in results_df.columns else 0

    if not results_df.empty:
        first_valid = results_df.iloc[0]
        model_name = str(first_valid.get("model") or model_name)
        gpu_name = str(first_valid.get("gpu_name") or gpu_name)
        dtype_str = str(first_valid.get("model_dtype") or dtype_str)
        max_tokens_cfg = str(first_valid.get("max_new_tokens") or max_tokens_cfg)
    elif not summary_df.empty and "model" in summary_df.columns:
        model_name = str(summary_df.iloc[0].get("model") or model_name)

    # Prepare JSON payload for interactive charts and table filtering
    summary_records: list[dict[str, Any]] = []
    for _, row in summary_df.iterrows():
        tech_id = str(row.get("technique_id", ""))
        meta = TECHNIQUE_METADATA.get(
            tech_id,
            {
                "code": tech_id.upper(),
                "title": str(row.get("technique_name", tech_id)),
                "category": "Custom Technique",
                "thinking_mode": "Configurable",
                "calls_per_question": "1+ calls",
                "brief": "Custom reasoning configuration evaluated in the pipeline.",
            },
        )
        q_run = safe_int(row.get("questions_run"), 0)
        acc_pct = round(safe_float(row.get("accuracy_percent"), safe_float(row.get("accuracy")) * 100.0), 2)
        summary_records.append(
            {
                "technique_id": tech_id,
                "code": meta["code"],
                "title": meta["title"],
                "technique_name": str(row.get("technique_name", meta["title"])),
                "category": meta["category"],
                "thinking_mode": meta["thinking_mode"],
                "calls_per_question": meta["calls_per_question"],
                "brief": meta["brief"],
                "questions_run": q_run,
                "ok_runs": safe_int(row.get("ok_runs"), q_run),
                "error_runs": safe_int(row.get("error_runs"), 0),
                "accuracy_percent": acc_pct,
                "avg_thinking_tokens": round(safe_float(row.get("avg_thinking_tokens")), 1),
                "avg_output_tokens": round(safe_float(row.get("avg_output_tokens")), 1),
                "avg_latency_seconds": round(safe_float(row.get("avg_latency_seconds")), 2),
                "avg_technique_time": round(
                    safe_float(
                        row.get("avg_technique_inference_time_seconds"),
                        safe_float(row.get("avg_latency_seconds")),
                    ),
                    2,
                ),
                "total_technique_time": round(
                    safe_float(row.get("total_technique_inference_time_seconds")), 1
                ),
                "natural_completions": safe_int(row.get("natural_think_completions")),
                "truncations": safe_int(row.get("thinking_truncations")),
                "forced_closures": safe_int(row.get("forced_thinking_closures")),
                "skipped_answers": safe_int(row.get("skipped_answer_phases")),
                "devanagari": safe_int(row.get("devanagari_outputs")),
                "hindu_arabic": safe_int(row.get("hindu_arabic_outputs")),
                "mixed": safe_int(row.get("mixed_outputs")),
                "unparsed": safe_int(row.get("unparsed_outputs")),
            }
        )

    # Prepare per-question sample records for the interactive Question Explorer (up to 300 rows)
    question_records: list[dict[str, Any]] = []
    if not results_df.empty:
        for _, r in results_df.head(500).iterrows():
            t_id = str(r.get("technique_id", ""))
            meta = TECHNIQUE_METADATA.get(t_id, {"code": t_id, "title": t_id})
            thinking_preview = str(r.get("thinking_text") or "")
            if len(thinking_preview) > 900:
                thinking_preview = thinking_preview[:900] + " ... [truncated in preview]"
            final_preview = str(r.get("final_response") or "")
            if len(final_preview) > 600:
                final_preview = final_preview[:600] + " ... [truncated in preview]"

            is_corr_raw = r.get("is_correct")
            is_corr = str(is_corr_raw).lower() == "true" or is_corr_raw is True
            question_records.append(
                {
                    "question_id": str(r.get("question_id", "")),
                    "technique_id": t_id,
                    "technique_code": meta.get("code", t_id),
                    "technique_title": meta.get("title", t_id),
                    "question_hi": str(r.get("question_hi", "")),
                    "gold_answer": str(r.get("gold_answer_normalized") or r.get("gold_answer_raw") or ""),
                    "predicted_answer": str(
                        r.get("predicted_answer_normalized") or r.get("extracted_answer_raw") or ""
                    ),
                    "numeral_system": str(r.get("predicted_numeral_system", "Unparsed")),
                    "is_correct": is_corr,
                    "thinking_tokens": safe_int(r.get("thinking_tokens")),
                    "output_tokens": safe_int(r.get("output_tokens")),
                    "latency_seconds": round(
                        safe_float(
                            r.get("technique_inference_time_seconds"),
                            safe_float(r.get("latency_seconds")),
                        ),
                        2,
                    ),
                    "stop_reason": str(r.get("thinking_stop_reason", "")),
                    "thinking_text": thinking_preview,
                    "final_response": final_preview,
                    "run_status": str(r.get("run_status", "ok")),
                }
            )

    # Compute top-level KPI cards
    if summary_records:
        best_acc_item = max(summary_records, key=lambda x: x["accuracy_percent"])
        best_acc_str = f"{best_acc_item['accuracy_percent']:.1f}% ({best_acc_item['code']})"
        lowest_tok_thinking = [
            x for x in summary_records if x["avg_thinking_tokens"] > 0
        ]
        if lowest_tok_thinking:
            leanest_item = min(lowest_tok_thinking, key=lambda x: x["avg_thinking_tokens"])
            leanest_str = f"{leanest_item['avg_thinking_tokens']:.0f} tok ({leanest_item['code']})"
        else:
            leanest_str = "N/A"
        mean_acc = sum(x["accuracy_percent"] for x in summary_records) / len(summary_records)
        mean_acc_str = f"{mean_acc:.1f}%"
    else:
        best_acc_str = "No runs yet"
        leanest_str = "No runs yet"
        mean_acc_str = "0.0%"

    # Build Technique Guide HTML cards (always renders all 12 techniques E1-E12)
    technique_cards_html = []
    summary_by_id = {x["technique_id"]: x for x in summary_records}
    for tech_id, meta in TECHNIQUE_METADATA.items():
        stat = summary_by_id.get(tech_id)
        if stat:
            badge_html = (
                f'<span class="metric-pill acc">Acc: {stat["accuracy_percent"]:.1f}%</span>'
                f'<span class="metric-pill tok">Think: {stat["avg_thinking_tokens"]:.0f} tok</span>'
                f'<span class="metric-pill time">{stat["avg_technique_time"]:.2f}s</span>'
            )
        else:
            badge_html = '<span class="metric-pill pending">Not in current CSV run</span>'

        technique_cards_html.append(
            f"""
            <div class="tech-card">
              <div class="tech-card-header">
                <div>
                  <span class="tech-code">{html.escape(meta["code"])}</span>
                  <span class="tech-cat">{html.escape(meta["category"])}</span>
                </div>
                <span class="tech-calls">{html.escape(meta["calls_per_question"])}</span>
              </div>
              <h3>{html.escape(meta["title"])}</h3>
              <p class="tech-id-label">ID: <code>{html.escape(tech_id)}</code> &bull; Mode: {html.escape(meta["thinking_mode"])}</p>
              <p class="tech-brief">{html.escape(meta["brief"])}</p>
              <div class="tech-metrics">{badge_html}</div>
            </div>
            """
        )

    summary_json = json.dumps(summary_records, ensure_ascii=False)
    questions_json = json.dumps(question_records, ensure_ascii=False)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Indic Mathematical Reasoning Benchmark — Results & Technique Report</title>
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.3/dist/chart.umd.min.js"></script>
  <style>
    :root {{
      --bg: #0b1020;
      --panel: #131b31;
      --panel-alt: #192340;
      --border: #28365e;
      --text: #e8eefc;
      --muted: #9fb0d9;
      --accent: #63b3ed;
      --accent-2: #4fd1c5;
      --success: #48bb78;
      --warn: #ecc94b;
      --danger: #fc8181;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.55;
    }}
    .container {{
      max-width: 1380px;
      margin: 0 auto;
      padding: 28px 24px 64px;
    }}
    header {{
      background: linear-gradient(135deg, #162244 0%, #0f172a 100%);
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 28px 32px;
      margin-bottom: 24px;
      box-shadow: 0 12px 32px rgba(0,0,0,0.35);
    }}
    .eyebrow {{
      display: inline-block;
      font-size: 0.78rem;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--accent-2);
      background: rgba(79, 209, 197, 0.12);
      border: 1px solid rgba(79, 209, 197, 0.35);
      padding: 4px 10px;
      border-radius: 999px;
      margin-bottom: 10px;
      font-weight: 600;
    }}
    h1 {{
      margin: 0 0 8px;
      font-size: 1.85rem;
      font-weight: 700;
      letter-spacing: -0.02em;
    }}
    .subtitle {{
      margin: 0;
      color: var(--muted);
      font-size: 0.96rem;
    }}
    .meta-bar {{
      display: flex;
      flex-wrap: wrap;
      gap: 16px;
      margin-top: 18px;
      padding-top: 16px;
      border-top: 1px solid var(--border);
      font-size: 0.85rem;
      color: var(--muted);
    }}
    .meta-bar span strong {{ color: var(--text); }}

    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
      gap: 16px;
      margin-bottom: 28px;
    }}
    .kpi-card {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 18px 20px;
    }}
    .kpi-label {{
      font-size: 0.8rem;
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: 0.05em;
    }}
    .kpi-value {{
      font-size: 1.55rem;
      font-weight: 700;
      margin-top: 6px;
      color: var(--text);
    }}
    .kpi-sub {{
      font-size: 0.78rem;
      color: var(--muted);
      margin-top: 4px;
    }}

    .nav-tabs {{
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      margin-bottom: 24px;
      border-bottom: 1px solid var(--border);
      padding-bottom: 12px;
    }}
    .tab-btn {{
      background: var(--panel);
      color: var(--muted);
      border: 1px solid var(--border);
      padding: 10px 18px;
      border-radius: 10px;
      cursor: pointer;
      font-weight: 600;
      font-size: 0.9rem;
      transition: all 0.15s ease;
    }}
    .tab-btn:hover {{
      color: var(--text);
      border-color: var(--accent);
    }}
    .tab-btn.active {{
      background: var(--accent);
      color: #0b1020;
      border-color: var(--accent);
    }}

    .tab-section {{ display: none; }}
    .tab-section.active {{ display: block; }}

    .section-title {{
      font-size: 1.3rem;
      margin: 0 0 6px;
      font-weight: 700;
    }}
    .section-desc {{
      margin: 0 0 20px;
      color: var(--muted);
      font-size: 0.92rem;
    }}

    /* Technique Guide Cards */
    .tech-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(320px, 1fr));
      gap: 16px;
    }}
    .tech-card {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 18px 20px;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
    }}
    .tech-card-header {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 10px;
    }}
    .tech-code {{
      background: var(--accent);
      color: #0b1020;
      font-weight: 800;
      font-size: 0.78rem;
      padding: 3px 8px;
      border-radius: 6px;
      margin-right: 8px;
    }}
    .tech-cat {{
      font-size: 0.78rem;
      color: var(--accent-2);
      font-weight: 600;
    }}
    .tech-calls {{
      font-size: 0.75rem;
      color: var(--muted);
      background: var(--panel-alt);
      padding: 3px 8px;
      border-radius: 6px;
    }}
    .tech-card h3 {{
      margin: 0 0 4px;
      font-size: 1.05rem;
    }}
    .tech-id-label {{
      margin: 0 0 10px;
      font-size: 0.8rem;
      color: var(--muted);
    }}
    .tech-brief {{
      margin: 0 0 14px;
      font-size: 0.88rem;
      color: #d2ddf7;
      flex-grow: 1;
    }}
    .tech-metrics {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      padding-top: 10px;
      border-top: 1px solid rgba(255,255,255,0.07);
    }}
    .metric-pill {{
      font-size: 0.76rem;
      font-weight: 600;
      padding: 3px 9px;
      border-radius: 999px;
    }}
    .metric-pill.acc {{ background: rgba(72, 187, 120, 0.18); color: #68d391; }}
    .metric-pill.tok {{ background: rgba(99, 179, 237, 0.18); color: #90cdf4; }}
    .metric-pill.time {{ background: rgba(236, 201, 75, 0.18); color: #f6e05e; }}
    .metric-pill.pending {{ background: rgba(160, 174, 192, 0.15); color: var(--muted); }}

    /* Charts */
    .chart-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(480px, 1fr));
      gap: 20px;
      margin-bottom: 24px;
    }}
    .chart-card {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 20px;
    }}
    .chart-card h3 {{
      margin: 0 0 12px;
      font-size: 1rem;
      color: var(--text);
    }}
    .chart-wrap {{
      position: relative;
      height: 320px;
    }}

    /* Tables */
    .table-wrap {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 12px;
      overflow-x: auto;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 0.86rem;
    }}
    th, td {{
      padding: 11px 14px;
      text-align: left;
      border-bottom: 1px solid var(--border);
    }}
    th {{
      background: var(--panel-alt);
      color: var(--muted);
      font-weight: 600;
      text-transform: uppercase;
      font-size: 0.75rem;
      letter-spacing: 0.04em;
      white-space: nowrap;
    }}
    tr:hover td {{
      background: rgba(99, 179, 237, 0.05);
    }}
    .badge-ok {{
      background: rgba(72, 187, 120, 0.2);
      color: #68d391;
      padding: 2px 8px;
      border-radius: 999px;
      font-weight: 600;
      font-size: 0.75rem;
    }}
    .badge-err {{
      background: rgba(252, 129, 129, 0.2);
      color: #fc8181;
      padding: 2px 8px;
      border-radius: 999px;
      font-weight: 600;
      font-size: 0.75rem;
    }}

    /* Filter Bar */
    .filter-bar {{
      display: flex;
      flex-wrap: wrap;
      gap: 12px;
      margin-bottom: 16px;
      background: var(--panel);
      padding: 14px 16px;
      border-radius: 12px;
      border: 1px solid var(--border);
    }}
    .filter-bar select, .filter-bar input {{
      background: var(--panel-alt);
      color: var(--text);
      border: 1px solid var(--border);
      padding: 8px 12px;
      border-radius: 8px;
      font-size: 0.88rem;
    }}
    details.trace-box {{
      margin-top: 6px;
      background: var(--panel-alt);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 8px 12px;
    }}
    details.trace-box summary {{
      cursor: pointer;
      color: var(--accent);
      font-weight: 600;
      font-size: 0.8rem;
    }}
    pre.trace-pre {{
      white-space: pre-wrap;
      word-break: break-word;
      font-size: 0.78rem;
      color: #d6e2ff;
      margin: 8px 0 0;
      max-height: 240px;
      overflow-y: auto;
    }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <span class="eyebrow">GSM8K-Indic &bull; Inference-Time Reasoning Evaluation</span>
      <h1>Mathematical Reasoning &amp; Token Efficiency Report</h1>
      <p class="subtitle">
        Comprehensive evaluation of 12 inference-time prompting, thinking-budget, cross-lingual pivot, and verification strategies on Hindi GSM8K word problems.
      </p>
      <div class="meta-bar">
        <span><strong>Model:</strong> {html.escape(model_name)}</span>
        <span><strong>Precision / Compute:</strong> {html.escape(dtype_str)}</span>
        <span><strong>GPU:</strong> {html.escape(gpu_name)}</span>
        <span><strong>Max Thinking Budget:</strong> {html.escape(max_tokens_cfg)} tokens</span>
        <span><strong>Results File:</strong> {html.escape(str(results_path or 'N/A'))}</span>
        <span><strong>Generated:</strong> {html.escape(generated_at)}</span>
      </div>
    </header>

    <div class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-label">Techniques Evaluated</div>
        <div class="kpi-value">{len(summary_records)} / 12</div>
        <div class="kpi-sub">Across {unique_questions} unique GSM8K-Hi questions ({total_rows} total runs)</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Top Technique Accuracy</div>
        <div class="kpi-value">{html.escape(best_acc_str)}</div>
        <div class="kpi-sub">Exact canonical numeric match against GSM8K gold</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Mean Accuracy (All Active)</div>
        <div class="kpi-value">{html.escape(mean_acc_str)}</div>
        <div class="kpi-sub">Averaged across evaluated techniques</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Leanest Thinking Trace</div>
        <div class="kpi-value">{html.escape(leanest_str)}</div>
        <div class="kpi-sub">Lowest average thinking tokens among thinking modes</div>
      </div>
    </div>

    <div class="nav-tabs">
      <button class="tab-btn active" onclick="switchTab('overview', this)">1. Summary &amp; Charts</button>
      <button class="tab-btn" onclick="switchTab('techniques', this)">2. Technique Guide (E1&ndash;E12 Explained)</button>
      <button class="tab-btn" onclick="switchTab('table', this)">3. Full Metrics Table</button>
      <button class="tab-btn" onclick="switchTab('explorer', this)">4. Question-Level Trace Explorer</button>
    </div>

    <!-- TAB 1: OVERVIEW & CHARTS -->
    <section id="tab-overview" class="tab-section active">
      <h2 class="section-title">Performance, Token Cost &amp; Completion Overview</h2>
      <p class="section-desc">
        Visual comparison of exact-match mathematical accuracy, thinking vs. final answer token consumption, latency, and numeral script distributions across each technique.
      </p>
      <div class="chart-grid">
        <div class="chart-card">
          <h3>Exact-Match Accuracy by Technique (%)</h3>
          <div class="chart-wrap"><canvas id="accChart"></canvas></div>
        </div>
        <div class="chart-card">
          <h3>Token Consumption: Thinking vs. Final Answer Tokens</h3>
          <div class="chart-wrap"><canvas id="tokenChart"></canvas></div>
        </div>
        <div class="chart-card">
          <h3>Accuracy vs. Average Thinking Tokens (Efficiency Frontier)</h3>
          <div class="chart-wrap"><canvas id="scatterChart"></canvas></div>
        </div>
        <div class="chart-card">
          <h3>Predicted Numeral Script Distribution (Devanagari vs. Hindu-Arabic)</h3>
          <div class="chart-wrap"><canvas id="scriptChart"></canvas></div>
        </div>
      </div>
    </section>

    <!-- TAB 2: TECHNIQUE EXPLANATIONS -->
    <section id="tab-techniques" class="tab-section">
      <h2 class="section-title">Brief Guide to the 12 Reasoning Techniques (E1&ndash;E12)</h2>
      <p class="section-desc">
        Each experiment tests a distinct hypothesis about how small reasoning models allocate thinking tokens, handle Hindi vs. English reasoning scripts, and recover from token-budget truncation.
      </p>
      <div class="tech-grid">
        {"".join(technique_cards_html)}
      </div>
    </section>

    <!-- TAB 3: FULL SUMMARY TABLE -->
    <section id="tab-table" class="tab-section">
      <h2 class="section-title">Aggregated Technique Summary Table</h2>
      <p class="section-desc">
        Complete metrics from <code>{html.escape(str(summary_path or 'summary CSV'))}</code> including accuracy, token usage, wall-clock inference time, natural thinking completions, and forced closures.
      </p>
      <div class="table-wrap">
        <table id="summaryTable">
          <thead>
            <tr>
              <th>Code</th>
              <th>Technique Name</th>
              <th>Questions</th>
              <th>Accuracy (%)</th>
              <th>Avg Think Tokens</th>
              <th>Avg Output Tokens</th>
              <th>Avg Time (s)</th>
              <th>Natural Finish</th>
              <th>Truncated</th>
              <th>Forced Close</th>
              <th>Devanagari / ASCII</th>
            </tr>
          </thead>
          <tbody id="summaryTableBody"></tbody>
        </table>
      </div>
    </section>

    <!-- TAB 4: QUESTION EXPLORER -->
    <section id="tab-explorer" class="tab-section">
      <h2 class="section-title">Question-by-Question Reasoning Trace Explorer</h2>
      <p class="section-desc">
        Filter individual question runs by technique, correctness, or numeral system to inspect the exact Hindi prompt, internal thinking trace, and extracted numeric prediction.
      </p>
      <div class="filter-bar">
        <select id="filterTech" onchange="renderExplorer()">
          <option value="ALL">All Techniques</option>
        </select>
        <select id="filterCorrect" onchange="renderExplorer()">
          <option value="ALL">All Outcomes (Correct &amp; Incorrect)</option>
          <option value="true">Correct Only</option>
          <option value="false">Incorrect Only</option>
        </select>
        <input type="text" id="filterSearch" placeholder="Search Question ID or Hindi text..." oninput="renderExplorer()" style="flex-grow:1;" />
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Question ID</th>
              <th>Technique</th>
              <th>Result</th>
              <th>Gold vs. Pred</th>
              <th>Numeral Script</th>
              <th>Think / Out Tokens</th>
              <th>Time (s)</th>
              <th>Question, Thinking Trace &amp; Final Response</th>
            </tr>
          </thead>
          <tbody id="explorerTableBody"></tbody>
        </table>
      </div>
    </section>
  </div>

  <script>
    const SUMMARY_DATA = {summary_json};
    const QUESTION_DATA = {questions_json};

    function switchTab(tabId, btn) {{
      document.querySelectorAll('.tab-section').forEach(el => el.classList.remove('active'));
      document.querySelectorAll('.tab-btn').forEach(el => el.classList.remove('active'));
      document.getElementById('tab-' + tabId).classList.add('active');
      btn.classList.add('active');
    }}

    function populateSummaryTable() {{
      const tbody = document.getElementById('summaryTableBody');
      if (!SUMMARY_DATA.length) {{
        tbody.innerHTML = '<tr><td colspan="11" style="text-align:center;color:#9fb0d9;padding:24px;">No experiment rows found yet. Run <code>python run_experiments.py</code> then re-run this report generator.</td></tr>';
        return;
      }}
      tbody.innerHTML = SUMMARY_DATA.map(row => `
        <tr>
          <td><span class="tech-code">${{row.code}}</span></td>
          <td><strong>${{row.title}}</strong><br><small style="color:#9fb0d9">${{row.technique_id}}</small></td>
          <td>${{row.questions_run}}</td>
          <td><strong style="color:#68d391">${{row.accuracy_percent.toFixed(2)}}%</strong></td>
          <td>${{row.avg_thinking_tokens.toFixed(1)}}</td>
          <td>${{row.avg_output_tokens.toFixed(1)}}</td>
          <td>${{row.avg_technique_time.toFixed(2)}}s</td>
          <td>${{row.natural_completions}}</td>
          <td>${{row.truncations}}</td>
          <td>${{row.forced_closures}}</td>
          <td>${{row.devanagari}} / ${{row.hindu_arabic}}</td>
        </tr>
      `).join('');
    }}

    function initFilters() {{
      const select = document.getElementById('filterTech');
      const seen = new Set();
      QUESTION_DATA.forEach(q => {{
        if (!seen.has(q.technique_id)) {{
          seen.add(q.technique_id);
          const opt = document.createElement('option');
          opt.value = q.technique_id;
          opt.textContent = `${{q.technique_code}} - ${{q.technique_title}}`;
          select.appendChild(opt);
        }}
      }});
    }}

    function escapeHtml(str) {{
      return String(str || '')
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;');
    }}

    function renderExplorer() {{
      const tbody = document.getElementById('explorerTableBody');
      const techFilter = document.getElementById('filterTech').value;
      const corrFilter = document.getElementById('filterCorrect').value;
      const query = (document.getElementById('filterSearch').value || '').toLowerCase();

      const filtered = QUESTION_DATA.filter(item => {{
        if (techFilter !== 'ALL' && item.technique_id !== techFilter) return false;
        if (corrFilter !== 'ALL' && String(item.is_correct) !== corrFilter) return false;
        if (query && !item.question_id.toLowerCase().includes(query) && !item.question_hi.toLowerCase().includes(query)) return false;
        return true;
      }}).slice(0, 100);

      if (!filtered.length) {{
        tbody.innerHTML = '<tr><td colspan="8" style="text-align:center;color:#9fb0d9;padding:24px;">No matching question rows found.</td></tr>';
        return;
      }}

      tbody.innerHTML = filtered.map(q => `
        <tr>
          <td><code>${{escapeHtml(q.question_id)}}</code></td>
          <td><span class="tech-code">${{escapeHtml(q.technique_code)}}</span> ${{escapeHtml(q.technique_title)}}</td>
          <td>${{q.is_correct ? '<span class="badge-ok">CORRECT</span>' : '<span class="badge-err">INCORRECT</span>'}}</td>
          <td>Gold: <strong>${{escapeHtml(q.gold_answer)}}</strong><br>Pred: <strong>${{escapeHtml(q.predicted_answer || 'None')}}</strong></td>
          <td>${{escapeHtml(q.numeral_system)}}</td>
          <td>${{q.thinking_tokens}} / ${{q.output_tokens}}</td>
          <td>${{q.latency_seconds}}s</td>
          <td>
            <div><strong>Q:</strong> ${{escapeHtml(q.question_hi)}}</div>
            <details class="trace-box">
              <summary>View Thinking Trace (${{q.thinking_tokens}} tokens &bull; ${{escapeHtml(q.stop_reason)}})</summary>
              <pre class="trace-pre">${{escapeHtml(q.thinking_text || '(No thinking trace)')}}</pre>
            </details>
            <details class="trace-box">
              <summary>View Final Response</summary>
              <pre class="trace-pre">${{escapeHtml(q.final_response || '(No final response)')}}</pre>
            </details>
          </td>
        </tr>
      `).join('');
    }}

    function renderCharts() {{
      if (!SUMMARY_DATA.length || typeof Chart === 'undefined') return;
      const labels = SUMMARY_DATA.map(d => `${{d.code}}: ${{d.title}}`);

      new Chart(document.getElementById('accChart'), {{
        type: 'bar',
        data: {{
          labels,
          datasets: [{{
            label: 'Accuracy (%)',
            data: SUMMARY_DATA.map(d => d.accuracy_percent),
            backgroundColor: '#48bb78',
            borderRadius: 6
          }}]
        }},
        options: {{
          responsive: true,
          maintainAspectRatio: false,
          plugins: {{ legend: {{ display: false }} }},
          scales: {{
            y: {{ beginAtZero: true, max: 100, ticks: {{ color: '#9fb0d9' }}, grid: {{ color: '#28365e' }} }},
            x: {{ ticks: {{ color: '#9fb0d9', maxRotation: 35, minRotation: 20 }}, grid: {{ display: false }} }}
          }}
        }}
      }});

      new Chart(document.getElementById('tokenChart'), {{
        type: 'bar',
        data: {{
          labels,
          datasets: [
            {{
              label: 'Avg Thinking Tokens',
              data: SUMMARY_DATA.map(d => d.avg_thinking_tokens),
              backgroundColor: '#63b3ed',
              borderRadius: 4
            }},
            {{
              label: 'Avg Final/Other Output Tokens',
              data: SUMMARY_DATA.map(d => Math.max(0, d.avg_output_tokens - d.avg_thinking_tokens)),
              backgroundColor: '#4fd1c5',
              borderRadius: 4
            }}
          ]
        }},
        options: {{
          responsive: true,
          maintainAspectRatio: false,
          scales: {{
            x: {{ stacked: true, ticks: {{ color: '#9fb0d9', maxRotation: 35 }}, grid: {{ display: false }} }},
            y: {{ stacked: true, beginAtZero: true, ticks: {{ color: '#9fb0d9' }}, grid: {{ color: '#28365e' }} }}
          }},
          plugins: {{ legend: {{ labels: {{ color: '#e8eefc' }} }} }}
        }}
      }});

      new Chart(document.getElementById('scatterChart'), {{
        type: 'scatter',
        data: {{
          datasets: [{{
            label: 'Techniques (Thinking Tokens vs Accuracy %)',
            data: SUMMARY_DATA.map(d => ({{ x: d.avg_thinking_tokens, y: d.accuracy_percent, label: d.code }})),
            backgroundColor: '#ecc94b',
            pointRadius: 7
          }}]
        }},
        options: {{
          responsive: true,
          maintainAspectRatio: false,
          scales: {{
            x: {{ title: {{ display: true, text: 'Avg Thinking Tokens', color: '#9fb0d9' }}, ticks: {{ color: '#9fb0d9' }}, grid: {{ color: '#28365e' }} }},
            y: {{ title: {{ display: true, text: 'Accuracy (%)', color: '#9fb0d9' }}, beginAtZero: true, max: 100, ticks: {{ color: '#9fb0d9' }}, grid: {{ color: '#28365e' }} }}
          }},
          plugins: {{
            tooltip: {{
              callbacks: {{
                label: ctx => `${{ctx.raw.label}}: ${{ctx.raw.y.toFixed(1)}}% @ ${{ctx.raw.x.toFixed(0)}} think tokens`
              }}
            }},
            legend: {{ labels: {{ color: '#e8eefc' }} }}
          }}
        }}
      }});

      new Chart(document.getElementById('scriptChart'), {{
        type: 'bar',
        data: {{
          labels,
          datasets: [
            {{ label: 'Devanagari (०-९)', data: SUMMARY_DATA.map(d => d.devanagari), backgroundColor: '#9f7aea' }},
            {{ label: 'Hindu-Arabic (0-9)', data: SUMMARY_DATA.map(d => d.hindu_arabic), backgroundColor: '#63b3ed' }},
            {{ label: 'Mixed', data: SUMMARY_DATA.map(d => d.mixed), backgroundColor: '#ecc94b' }},
            {{ label: 'Unparsed', data: SUMMARY_DATA.map(d => d.unparsed), backgroundColor: '#fc8181' }}
          ]
        }},
        options: {{
          responsive: true,
          maintainAspectRatio: false,
          scales: {{
            x: {{ stacked: true, ticks: {{ color: '#9fb0d9', maxRotation: 35 }}, grid: {{ display: false }} }},
            y: {{ stacked: true, beginAtZero: true, ticks: {{ color: '#9fb0d9' }}, grid: {{ color: '#28365e' }} }}
          }},
          plugins: {{ legend: {{ labels: {{ color: '#e8eefc' }} }} }}
        }}
      }});
    }}

    populateSummaryTable();
    initFilters();
    renderExplorer();
    renderCharts();
  </script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results",
        default=None,
        help="Path to the detailed results CSV (auto-detects Gemma-4 or Qwen3 results if omitted)",
    )
    parser.add_argument(
        "--summary",
        default=None,
        help="Path to the technique summary CSV (auto-computed from results CSV if missing)",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT_HTML,
        help="Output path for the generated HTML report (default: results/reasoning_experiments_report.html)",
    )
    args = parser.parse_args()

    results_path, summary_path = resolve_input_files(args.results, args.summary)

    results_df = pd.DataFrame()
    summary_df = pd.DataFrame()

    if results_path and results_path.exists() and results_path.stat().st_size > 0:
        print(f"Loading detailed results CSV: {results_path}")
        results_df = pd.read_csv(results_path, encoding="utf-8-sig")
        # Always compute fresh summary from results_df so the report is 100% up-to-date
        summary_df = compute_summary_from_results(results_df)
        if summary_path:
            summary_path.parent.mkdir(parents=True, exist_ok=True)
            summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")
            print(f"Updated technique summary CSV: {summary_path}")
    elif summary_path and summary_path.exists() and summary_path.stat().st_size > 0:
        print(f"Detailed results CSV not found; loading summary CSV directly: {summary_path}")
        summary_df = pd.read_csv(summary_path, encoding="utf-8-sig")
    else:
        print(
            "No existing results or summary CSV found yet. "
            "Generating HTML report with the complete E1-E12 Technique Guide template."
        )

    html_content = build_html_report(results_df, summary_df, results_path, summary_path)
    output_html_path = Path(args.output)
    output_html_path.parent.mkdir(parents=True, exist_ok=True)
    output_html_path.write_text(html_content, encoding="utf-8")
    print(f"HTML report successfully generated: {output_html_path.resolve()}")


if __name__ == "__main__":
    main()
