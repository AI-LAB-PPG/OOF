#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
replot_select.py
oof_pipeline.py 의 select 결과(select/sessions.csv, candidates.csv, summary.json)만 읽어서
select_train_sessions.py 와 같은 그림을 다시 그린다. (학습/판정은 다시 하지 않음, 몇 초)

예)  python replot_select.py --select_dir try_2\\oof_runs\\select
출력: <select_dir>/plots/
  session_overview_posture_q.png, session_overview_hybrid.png, rule_summary.png,
  score_hist.png, candidate_heatmap.png
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import select_train_sessions as sts  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="oof_pipeline select 결과 그림 다시 그리기")
    ap.add_argument("--select_dir", required=True, help="oof_pipeline 출력의 select 폴더")
    # 아래는 oof_pipeline / select_train_sessions 기본값과 같음 (바꿔서 돌렸다면 같은 값으로)
    ap.add_argument("--rule", default=None, help="기본: summary.json 의 rule")
    ap.add_argument("--agg", default="median")
    ap.add_argument("--drop_frac", type=float, default=0.3)
    ap.add_argument("--hybrid_min_score_l", type=float, default=0.45)
    ap.add_argument("--hybrid_drop_frac_s", type=float, default=0.3)
    args = ap.parse_args()

    d = Path(args.select_dir)
    s = pd.read_csv(d / "sessions.csv", encoding="utf-8-sig")
    cand = pd.read_csv(d / "candidates.csv", encoding="utf-8-sig")
    summ = json.loads((d / "summary.json").read_text(encoding="utf-8"))
    thr = float(summ.get("threshold_rule_median", 0.5))
    args.rule = args.rule or summ.get("rule", "hybrid")
    for c in [c for c in s.columns if c.startswith("include")]:
        s[c] = s[c].astype(str).str.lower().isin(["true", "1"])
    sts.make_plots(s, cand, thr, args, d)


if __name__ == "__main__":
    main()