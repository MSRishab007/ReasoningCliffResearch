#!/usr/bin/env python3
"""Compare 2 or more evaluated models on their exact matched question intersection
and generate a unified CSV + interactive Multi-Model Pareto HTML dashboard.

Usage:
  python report_pareto.py --runs Baseline=results/baseline_results.csv SFT=results/sft_results.csv RL=results/grpo_results.csv
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from common import compute_summary_df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs",
        nargs="+",
        required=True,
        help="List of Label=path/to/results.csv entries to compare on their matched question intersection",
    )
    parser.add_argument("--out-csv", default="results/multi_model_comparison.csv")
    parser.add_argument("--out-html", default="results/multi_model_pareto_report.html")
    args = parser.parse_args()

    loaded: dict[str, pd.DataFrame] = {}
    common_qids: set[str] | None = None

    for item in args.runs:
        if "=" not in item:
            raise ValueError(f"Expected Label=path/to/file.csv, got: {item}")
        label, path_str = item.split("=", 1)
        p = Path(path_str)
        if not p.exists():
            raise FileNotFoundError(f"Results file not found: {p}")
        df = pd.read_csv(p, encoding="utf-8-sig", low_memory=False)
        loaded[label] = df
        qset = set(df["question_id"].unique())
        common_qids = qset if common_qids is None else common_qids.intersection(qset)

    if not common_qids:
        raise RuntimeError("No overlapping question_ids found across the supplied runs.")

    rows = []
    for label, df in loaded.items():
        s = compute_summary_df(df[df["question_id"].isin(common_qids)])
        for _, r in s.iterrows():
            rows.append({
                "model": label,
                "lang": str(r["language"]),
                "tech": str(r["technique_id"]),
                "qs": int(r["questions_run"]),
                "acc": float(r["accuracy_percent"]),
                "tok": float(r["avg_thinking_tokens"]),
                "fin": float(r["natural_finish_rate_pct"]),
                "bloat": float(r["token_bloat_vs_en"]),
                "time": float(r["avg_total_time_sec"]),
            })

    out_df = pd.DataFrame(rows)
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.out_csv, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 98)
    print(f"MULTI-MODEL APPLES-TO-APPLES COMPARISON ({len(common_qids)} MATCHED QUESTIONS)")
    print("=" * 98)
    print(out_df.to_string(index=False))
    print("=" * 98)

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    html_out = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>Multi-Model Pareto Evaluation Dashboard</title>
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.3/dist/chart.umd.min.js"></script>
  <style>
    body {{ margin:0; background:#0b1020; color:#ebf1ff; font-family:'Inter',sans-serif; }}
    .wrap {{ max-width:1360px; margin:0 auto; padding:28px 24px 60px; }}
    header {{ background:#131c33; border:1px solid #2a3b68; border-radius:16px; padding:24px 28px; margin-bottom:20px; }}
    h1 {{ margin:0 0 8px; font-size:1.7rem; }}
    .sub {{ color:#9cb0d9; margin:0; font-size:0.92rem; }}
    .controls {{ display:flex; gap:12px; margin-bottom:18px; background:#131c33; padding:12px 16px; border-radius:12px; border:1px solid #2a3b68; }}
    select {{ background:#1a2644; color:#ebf1ff; border:1px solid #2a3b68; padding:8px 12px; border-radius:8px; }}
    .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(420px,1fr)); gap:18px; margin-bottom:22px; }}
    .card {{ background:#131c33; border:1px solid #2a3b68; border-radius:14px; padding:18px; }}
    .chart-box {{ position:relative; height:290px; }}
    table {{ width:100%; border-collapse:collapse; background:#131c33; border-radius:14px; overflow:hidden; font-size:0.86rem; }}
    th, td {{ padding:10px 13px; border-bottom:1px solid #2a3b68; text-align:left; }}
    th {{ background:#1a2644; color:#9cb0d9; text-transform:uppercase; font-size:0.74rem; }}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <h1>Multi-Model Pareto Evaluation ({len(common_qids)} Matched Questions)</h1>
      <p class="sub">Generated {now_str}</p>
    </header>
    <div class="controls">
      <label>Language: <select id="langSel" onchange="render()"><option value="hi">Hindi (hi)</option><option value="en">English (en)</option></select></label>
      <label>Technique: <select id="techSel" onchange="render()"><option value="native">E3 - Native</option><option value="answer_trigger">E11 - Natural Trigger</option><option value="answer_trigger_forced">E12 - Forced Trigger</option></select></label>
    </div>
    <div class="grid">
      <div class="card"><h3>Accuracy (%)</h3><div class="chart-box"><canvas id="cAcc"></canvas></div></div>
      <div class="card"><h3>Average Thinking Tokens</h3><div class="chart-box"><canvas id="cTok"></canvas></div></div>
      <div class="card"><h3>Natural Finish Rate (%)</h3><div class="chart-box"><canvas id="cFin"></canvas></div></div>
      <div class="card"><h3>Average Latency (s / question)</h3><div class="chart-box"><canvas id="cTime"></canvas></div></div>
    </div>
    <table>
      <thead><tr><th>Model</th><th>Lang</th><th>Tech</th><th>Qs</th><th>Acc %</th><th>Think Tok</th><th>Finish %</th><th>Bloat</th><th>Time (s)</th></tr></thead>
      <tbody id="tBody"></tbody>
    </table>
  </div>
  <script>
    const DATA = {json.dumps(rows, ensure_ascii=False)};
    const COLORS = ['#9f7aea', '#63b3ed', '#48bb78', '#ecc94b', '#fc8181', '#4fd1c5'];
    let charts = [];
    function render() {{
      const l = langSel.value, t = techSel.value;
      const sub = DATA.filter(r => r.lang === l && r.tech === t);
      charts.forEach(c => c.destroy()); charts = [];
      const labels = sub.map(r => r.model);
      const mk = (id, key, max) => charts.push(new Chart(document.getElementById(id), {{
        type:'bar',
        data:{{ labels, datasets:[{{ data:sub.map(r=>r[key]), backgroundColor:COLORS, borderRadius:6 }}] }},
        options:{{ responsive:true, maintainAspectRatio:false, scales:{{ y:{{ beginAtZero:true, max, ticks:{{color:'#9cb0d9'}}, grid:{{color:'#2a3b68'}} }}, x:{{ ticks:{{color:'#ebf1ff'}} }} }}, plugins:{{ legend:{{ display:false }} }} }}
      }}));
      mk('cAcc','acc',100); mk('cTok','tok',undefined); mk('cFin','fin',100); mk('cTime','time',undefined);
      tBody.innerHTML = DATA.map(r => `<tr><td><b>${{r.model}}</b></td><td>${{r.lang}}</td><td><code>${{r.tech}}</code></td><td>${{r.qs}}</td><td><b>${{r.acc.toFixed(1)}}%</b></td><td>${{r.tok.toFixed(1)}}</td><td>${{r.fin.toFixed(1)}}%</td><td>${{r.bloat.toFixed(2)}}x</td><td>${{r.time.toFixed(1)}}s</td></tr>`).join('');
    }}
    render();
  </script>
</body>
</html>"""
    Path(args.out_html).write_text(html_out, encoding="utf-8")
    print(f"\nSaved Pareto CSV:  {Path(args.out_csv).resolve()}")
    print(f"Saved Pareto HTML: {Path(args.out_html).resolve()}")


if __name__ == "__main__":
    main()
