#!/usr/bin/env python3
"""Generate an interactive HTML + CSV comparison report between a Baseline CSV and a Trained Model CSV.

Computes strictly matched apples-to-apples deltas on the intersection of `question_id`s
and builds a side-by-side thinking-trace diff explorer.
"""
from __future__ import annotations

import argparse
import html
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from common import compute_summary_df

TECHNIQUE_META = {
    "answer_trigger": {"code": "E11", "title": "Natural Answer-Trigger (Two-Phase)"},
    "answer_trigger_forced": {"code": "E12", "title": "Forced Closure Control (Two-Phase)"},
    "native": {"code": "E3", "title": "Baseline Native Thinking (Single-Call)"},
}


def build_comparison_records(base_sum: pd.DataFrame, eval_sum: pd.DataFrame) -> list[dict[str, Any]]:
    if base_sum.empty or eval_sum.empty:
        return []
    merged = pd.merge(base_sum, eval_sum, on=["language", "technique_id"], how="inner", suffixes=("_base", "_eval"))
    order_map = {"answer_trigger": 0, "answer_trigger_forced": 1, "native": 2}
    merged["_ord"] = merged["technique_id"].map(lambda x: order_map.get(str(x), 99))
    merged = merged.sort_values(["language", "_ord"]).drop(columns=["_ord"])

    records: list[dict[str, Any]] = []
    for _, r in merged.iterrows():
        tid = str(r["technique_id"])
        lang = str(r["language"])
        meta = TECHNIQUE_META.get(tid, {"code": tid.upper(), "title": tid})
        acc_b, acc_e = float(r["accuracy_percent_base"]), float(r["accuracy_percent_eval"])
        tok_b, tok_e = float(r["avg_thinking_tokens_base"]), float(r["avg_thinking_tokens_eval"])
        fin_b, fin_e = float(r["natural_finish_rate_pct_base"]), float(r["natural_finish_rate_pct_eval"])
        bloat_b, bloat_e = float(r["token_bloat_vs_en_base"]), float(r["token_bloat_vs_en_eval"])
        tok_pct = round(((tok_e - tok_b) / tok_b) * 100.0, 2) if tok_b > 0 else 0.0
        records.append({
            "language": lang,
            "language_name": "Hindi" if lang == "hi" else "English",
            "technique_id": tid,
            "code": meta["code"],
            "title": meta["title"],
            "q_base": int(r["questions_run_base"]),
            "q_eval": int(r["questions_run_eval"]),
            "acc_base": round(acc_b, 2),
            "acc_eval": round(acc_e, 2),
            "acc_delta": round(acc_e - acc_b, 2),
            "think_tok_base": round(tok_b, 1),
            "think_tok_eval": round(tok_e, 1),
            "think_tok_delta": round(tok_e - tok_b, 1),
            "think_tok_delta_pct": tok_pct,
            "finish_base": round(fin_b, 2),
            "finish_eval": round(fin_e, 2),
            "bloat_base": round(bloat_b, 2),
            "bloat_eval": round(bloat_e, 2),
        })
    return records


def build_paired_records(base_df: pd.DataFrame, eval_df: pd.DataFrame) -> list[dict[str, Any]]:
    b_sub = base_df.drop_duplicates(subset=["question_id", "language", "technique_id"])
    e_sub = eval_df.drop_duplicates(subset=["question_id", "language", "technique_id"])
    joined = pd.merge(b_sub, e_sub, on=["question_id", "language", "technique_id"], how="inner", suffixes=("_base", "_eval"))

    paired: list[dict[str, Any]] = []
    for _, r in joined.iterrows():
        tid = str(r["technique_id"])
        meta = TECHNIQUE_META.get(tid, {"code": tid.upper()})
        c_b = str(r.get("is_correct_base", "")).lower() == "true"
        c_e = str(r.get("is_correct_eval", "")).lower() == "true"
        if not c_b and c_e:
            tr, tr_lbl = "improved", "Improved (Wrong -> Right)"
        elif c_b and not c_e:
            tr, tr_lbl = "regressed", "Regressed (Right -> Wrong)"
        elif c_b and c_e:
            tr, tr_lbl = "both_correct", "Both Correct"
        else:
            tr, tr_lbl = "both_wrong", "Both Wrong"

        t_b = int(float(r.get("thinking_tokens_base", 0) or 0))
        t_e = int(float(r.get("thinking_tokens_eval", 0) or 0))
        paired.append({
            "question_id": str(r["question_id"]),
            "language": str(r["language"]),
            "technique_id": tid,
            "code": meta["code"],
            "question_text": str(r.get("question_text_eval") or r.get("question_text_base") or ""),
            "gold": str(r.get("gold_answer_normalized_eval") or r.get("gold_answer_normalized_base") or ""),
            "pred_base": str(r.get("predicted_answer_normalized_base", "")),
            "pred_eval": str(r.get("predicted_answer_normalized_eval", "")),
            "transition": tr,
            "transition_label": tr_lbl,
            "think_tok_base": t_b,
            "think_tok_eval": t_e,
            "think_tok_diff": t_e - t_b,
            "thinking_base": str(r.get("thinking_text_base", "")),
            "thinking_eval": str(r.get("thinking_text_eval", "")),
            "final_base": str(r.get("final_response_base", "")),
            "final_eval": str(r.get("final_response_eval", "")),
        })
    return paired


def build_html(comp_records: list[dict[str, Any]], paired: list[dict[str, Any]], base_label: str, eval_label: str) -> str:
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    improved = sum(1 for x in paired if x["transition"] == "improved")
    regressed = sum(1 for x in paired if x["transition"] == "regressed")
    both_ok = sum(1 for x in paired if x["transition"] == "both_correct")
    both_bad = sum(1 for x in paired if x["transition"] == "both_wrong")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>{html.escape(base_label)} vs. {html.escape(eval_label)} — Evaluation Report</title>
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.3/dist/chart.umd.min.js"></script>
  <style>
    body {{ margin:0; background:#0b1020; color:#ebf1ff; font-family:'Inter',sans-serif; }}
    .wrap {{ max-width:1380px; margin:0 auto; padding:28px 24px 60px; }}
    header {{ background:#131c33; border:1px solid #2a3b68; border-radius:16px; padding:24px 28px; margin-bottom:20px; }}
    h1 {{ margin:0 0 8px; font-size:1.7rem; }}
    .sub {{ color:#9cb0d9; margin:0; font-size:0.92rem; }}
    .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:14px; margin-bottom:20px; }}
    .kpi {{ background:#131c33; border:1px solid #2a3b68; border-radius:12px; padding:14px 18px; }}
    .kpi .lbl {{ font-size:0.75rem; color:#9cb0d9; text-transform:uppercase; }}
    .kpi .val {{ font-size:1.5rem; font-weight:700; margin-top:4px; }}
    .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(420px,1fr)); gap:18px; margin-bottom:22px; }}
    .card {{ background:#131c33; border:1px solid #2a3b68; border-radius:14px; padding:18px; }}
    .chart-box {{ position:relative; height:290px; }}
    table {{ width:100%; border-collapse:collapse; background:#131c33; border-radius:14px; overflow:hidden; font-size:0.85rem; margin-bottom:22px; }}
    th, td {{ padding:10px 12px; border-bottom:1px solid #2a3b68; text-align:left; vertical-align:top; }}
    th {{ background:#1a2644; color:#9cb0d9; text-transform:uppercase; font-size:0.73rem; }}
    .pill {{ padding:3px 8px; border-radius:999px; font-weight:700; font-size:0.74rem; display:inline-block; }}
    .pos {{ background:rgba(72,187,120,0.2); color:#48bb78; }}
    .neg {{ background:rgba(252,129,129,0.2); color:#fc8181; }}
    .neu {{ background:rgba(156,176,217,0.15); color:#9cb0d9; }}
    .filters {{ display:flex; flex-wrap:wrap; gap:10px; margin-bottom:14px; background:#131c33; padding:12px; border-radius:12px; border:1px solid #2a3b68; }}
    .filters select, .filters input {{ background:#1a2644; color:#ebf1ff; border:1px solid #2a3b68; padding:7px 10px; border-radius:8px; }}
    details {{ background:#1a2644; border:1px solid #2a3b68; border-radius:8px; padding:6px 10px; margin-top:6px; }}
    summary {{ cursor:pointer; color:#63b3ed; font-weight:600; font-size:0.78rem; }}
    pre {{ white-space:pre-wrap; word-break:break-word; font-size:0.76rem; max-height:200px; overflow-y:auto; }}
    .sbs {{ display:grid; grid-template-columns:1fr 1fr; gap:8px; }}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <h1>{html.escape(base_label)} vs. {html.escape(eval_label)}</h1>
      <p class="sub">Apples-to-apples matched question evaluation &bull; Generated {now_str}</p>
    </header>
    <div class="kpis">
      <div class="kpi"><div class="lbl">Retained Correct</div><div class="val" style="color:#48bb78">{both_ok}</div></div>
      <div class="kpi"><div class="lbl">Improved (Wrong &rarr; Right)</div><div class="val" style="color:#4fd1c5">+{improved}</div></div>
      <div class="kpi"><div class="lbl">Regressed (Right &rarr; Wrong)</div><div class="val" style="color:#fc8181">-{regressed}</div></div>
      <div class="kpi"><div class="lbl">Both Wrong</div><div class="val" style="color:#9cb0d9">{both_bad}</div></div>
    </div>
    <div class="grid">
      <div class="card"><h3>Accuracy (%)</h3><div class="chart-box"><canvas id="cAcc"></canvas></div></div>
      <div class="card"><h3>Average Thinking Tokens</h3><div class="chart-box"><canvas id="cTok"></canvas></div></div>
    </div>
    <table>
      <thead><tr><th>Lang</th><th>Technique</th><th>Matched Qs</th><th>Base Acc</th><th>Eval Acc</th><th>Acc Delta</th><th>Base Tok</th><th>Eval Tok</th><th>Tok Change</th><th>Finish (Base &rarr; Eval)</th></tr></thead>
      <tbody id="deltaBody"></tbody>
    </table>
    <div class="filters">
      <select id="fLang" onchange="renderPaired()"><option value="ALL">All Languages</option><option value="hi">Hindi</option><option value="en">English</option></select>
      <select id="fTech" onchange="renderPaired()"><option value="ALL">All Techniques</option><option value="answer_trigger">E11</option><option value="answer_trigger_forced">E12</option><option value="native">E3</option></select>
      <select id="fTr" onchange="renderPaired()"><option value="ALL">All Transitions</option><option value="improved">Improved</option><option value="regressed">Regressed</option><option value="both_correct">Both Correct</option><option value="both_wrong">Both Wrong</option></select>
      <input id="fQ" placeholder="Search ID or text..." oninput="renderPaired()" style="flex:1;" />
    </div>
    <table>
      <thead><tr><th>Question ID</th><th>Lang/Tech</th><th>Transition</th><th>Gold / Preds</th><th>Tokens</th><th>Side-by-Side Thinking Traces</th></tr></thead>
      <tbody id="pairedBody"></tbody>
    </table>
  </div>
  <script>
    const COMP = {json.dumps(comp_records, ensure_ascii=False)};
    const PAIRED = {json.dumps(paired, ensure_ascii=False)};
    const esc = s => String(s||'').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');

    document.getElementById('deltaBody').innerHTML = COMP.map(r => `
      <tr>
        <td><strong>${{r.language_name}}</strong></td>
        <td>${{r.code}}: ${{esc(r.title)}}</td>
        <td>${{r.q_eval}}</td>
        <td>${{r.acc_base.toFixed(1)}}%</td>
        <td><strong>${{r.acc_eval.toFixed(1)}}%</strong></td>
        <td><span class="pill ${{r.acc_delta>0?'pos':(r.acc_delta<0?'neg':'neu')}}">${{r.acc_delta>0?'+':''}}${{r.acc_delta.toFixed(1)}}%</span></td>
        <td>${{r.think_tok_base.toFixed(1)}}</td>
        <td><strong>${{r.think_tok_eval.toFixed(1)}}</strong></td>
        <td><span class="pill ${{r.think_tok_delta_pct<-1?'pos':(r.think_tok_delta_pct>1?'neg':'neu')}}">${{r.think_tok_delta_pct>0?'+':''}}${{r.think_tok_delta_pct.toFixed(1)}}%</span></td>
        <td>${{r.finish_base.toFixed(1)}}% &rarr; <strong>${{r.finish_eval.toFixed(1)}}%</strong></td>
      </tr>`).join('');

    const labels = COMP.map(r => r.language.toUpperCase() + ' ' + r.code);
    const mk = (id, bk, ek, max) => new Chart(document.getElementById(id), {{
      type:'bar',
      data:{{ labels, datasets:[
        {{ label:{json.dumps(base_label)}, data:COMP.map(d=>d[bk]), backgroundColor:'#9f7aea', borderRadius:6 }},
        {{ label:{json.dumps(eval_label)}, data:COMP.map(d=>d[ek]), backgroundColor:'#4fd1c5', borderRadius:6 }}
      ]}},
      options:{{ responsive:true, maintainAspectRatio:false, scales:{{ y:{{ beginAtZero:true, max, ticks:{{color:'#9cb0d9'}}, grid:{{color:'#2a3b68'}} }}, x:{{ ticks:{{color:'#ebf1ff'}} }} }}, plugins:{{ legend:{{ labels:{{color:'#ebf1ff'}} }} }} }}
    }});
    mk('cAcc','acc_base','acc_eval',100);
    mk('cTok','think_tok_base','think_tok_eval',undefined);

    function renderPaired() {{
      const l=fLang.value, t=fTech.value, tr=fTr.value, q=fQ.value.toLowerCase();
      const rows = PAIRED.filter(r => (l==='ALL'||r.language===l) && (t==='ALL'||r.technique_id===t) && (tr==='ALL'||r.transition===tr) && (!q||r.question_id.toLowerCase().includes(q)||r.question_text.toLowerCase().includes(q)));
      pairedBody.innerHTML = rows.slice(0, 200).map(r => `
        <tr>
          <td><code>${{esc(r.question_id)}}</code></td>
          <td>${{r.language.toUpperCase()}} / <strong>${{r.code}}</strong></td>
          <td><span class="pill ${{r.transition==='improved'?'pos':(r.transition==='regressed'?'neg':'neu')}}">${{esc(r.transition_label)}}</span></td>
          <td>Gold: <b>${{esc(r.gold)}}</b><br>Base: ${{esc(r.pred_base)}}<br>Eval: <b>${{esc(r.pred_eval)}}</b></td>
          <td>${{r.think_tok_base}} &rarr; <b>${{r.think_tok_eval}}</b> (${{r.think_tok_diff>0?'+':''}}${{r.think_tok_diff}})</td>
          <td><div><b>Q:</b> ${{esc(r.question_text)}}</div>
            <div class="sbs">
              <details><summary>Base Trace (${{r.think_tok_base}} tok)</summary><pre>${{esc(r.thinking_base)}}</pre></details>
              <details><summary>Eval Trace (${{r.think_tok_eval}} tok)</summary><pre>${{esc(r.thinking_eval)}}</pre></details>
            </div>
          </td>
        </tr>`).join('');
    }}
    renderPaired();
  </script>
</body>
</html>"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", default="results/baseline_results.csv", help="Baseline results CSV")
    parser.add_argument("--eval", required=True, help="Trained model results CSV to compare against baseline")
    parser.add_argument("--base-label", default="Baseline")
    parser.add_argument("--eval-label", default="Trained Model")
    parser.add_argument("--out-csv", default="results/comparison_summary.csv")
    parser.add_argument("--out-html", default="results/comparison_report.html")
    args = parser.parse_args()

    base_df = pd.read_csv(args.baseline, encoding="utf-8-sig", low_memory=False)
    eval_df = pd.read_csv(args.eval, encoding="utf-8-sig", low_memory=False)

    common_q = set(base_df["question_id"]).intersection(set(eval_df["question_id"]))
    if not common_q:
        raise RuntimeError("No overlapping question_ids found between the two CSVs.")

    base_matched = base_df[base_df["question_id"].isin(common_q)]
    eval_matched = eval_df[eval_df["question_id"].isin(common_q)]

    comp = build_comparison_records(compute_summary_df(base_matched), compute_summary_df(eval_matched))
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(comp).to_csv(args.out_csv, index=False, encoding="utf-8-sig")

    print(f"\nMatched {len(common_q)} common questions:")
    print(pd.DataFrame(comp)[["language", "code", "acc_base", "acc_eval", "acc_delta", "think_tok_base", "think_tok_eval", "think_tok_delta_pct"]].to_string(index=False))

    paired = build_paired_records(base_matched, eval_matched)
    html_out = build_html(comp, paired, args.base_label, args.eval_label)
    Path(args.out_html).write_text(html_out, encoding="utf-8")
    print(f"\nSaved comparison CSV:  {Path(args.out_csv).resolve()}")
    print(f"Saved comparison HTML: {Path(args.out_html).resolve()}")


if __name__ == "__main__":
    main()
