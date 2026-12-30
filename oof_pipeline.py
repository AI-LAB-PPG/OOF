#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
oof_pipeline.py
=================
Group K-Fold Out-of-Fold(OOF) 방식으로 Step1 -> Step2 -> Step3 를 한 번에 돌리는 코드.

기존 코드는 그대로 두고 subprocess / import 로 호출만 한다.
  step1 학습      : train_full.py (기본, train_code.py 를 import 해서 CV 후 전체 refit)
                    또는 train_code.py 그대로 (--trainer cv_best)
  calib sweep     : 1_cali_sweep_test.py                (step2_calib_model)
  good/bad 라벨   : 2_cali_label.py                     (step2_calib_model)
  calib 모델 학습 : 4_train_calib_classifier.py         (step2_calib_model)
  세션 판정/선별  : select_train_sessions.py 의 함수들  (이 폴더) - judge_file / session_scores / apply_rules / copy_root
  최종 비교       : compare_models.py                   (이 폴더)

바뀌는 것은 "누가 어떤 데이터로 학습하고 어떤 세션을 판정하느냐" 뿐이다.
  - train 세션(= data_root 에서 final_test_data 사람 제외)을 사람 단위 K개 그룹(A..E)으로 나눈다.
  - fold k : 그룹 k 를 뺀 나머지로 step1 학습 -> 그 모델로 그룹 k 세션 calib sweep (OOF 정확도)
  - OOF 정확도 전체(108 세션)를 모아 한 번에 Absolute 라벨링
  - fold k : 그룹 k 를 뺀 나머지 라벨로 calib 모델 학습 -> 그룹 k 세션 p_good 판정 (OOF p_good)
  - OOF p_good 전체로 Hybrid 선별 -> 남은 세션으로 최종 apnea 모델 재학습
  - final_test_data 에서 기존 step1 모델과 비교

단계 (--start_stage / --stop_stage 로 일부만 실행 가능)
  split    : 사람 단위 fold 분할                        -> split/folds.csv
  step1    : fold별 apnea 모델 학습                     -> fold{k}/step1_model/best_c_stream_change_model.pt
  sweep    : fold별 OOF calib sweep                     -> sweep/calib_sweep_all.csv (전체 OOF)
  label    : OOF 정확도로 good/bad 라벨                 -> label/oof/calib_labels.csv
  calib    : fold별 calib 모델 학습                     -> fold{k}/calib_model/calib_classifier.joblib
  calib_final : OOF 라벨 전체로 최종 calib 모델 학습    -> calib_final_model/calib_classifier.joblib
             (선별에는 안 쓰임. 새 데이터 / 실사용 판정용)
  select   : OOF p_good + Hybrid 선별                   -> select/sessions.csv, select/plots/, select/train_data_root/
  step3    : 선별된 세션으로 최종 모델 학습             -> step3_model/best_c_stream_change_model.pt
  baseline : (--with_baseline) 선별 없이 train 전체 학습 -> baseline_model/best_c_stream_change_model.pt
  compare  : final_test_data 에서 모델 비교             -> compare/

실행 예 (Windows, step3_retrain 폴더에서)
  python oof_pipeline.py ^
    --data_root "D:\\watch7_pyppgdb_algorithm" ^
    --full_data_root "D:\\워치7 숨참기 데이터" ^
    --test_root final_test_data ^
    --step2_dir ..\\step2_calib_model ^
    --step1_model ..\\step1_apnea_model\\output_train\\best_c_stream_change_model.pt ^
    --outdir oof_runs\\run01
"""
from __future__ import annotations

import argparse
import json
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import select_train_sessions as sts  # noqa: E402  (기존 선별 코드의 함수를 그대로 사용)

STAGES = ["split", "step1", "sweep", "label", "calib", "calib_final", "select", "step3", "baseline", "compare"]
MODEL_FILE = "best_c_stream_change_model.pt"


# ============================================================
# 공통 유틸
# ============================================================

def log(msg: str):
    print(f"[OOF {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run_cmd(cmd: List[str], cwd: Path, log_path: Path):
    """기존 스크립트를 subprocess 로 실행. 콘솔 출력은 log 파일에도 남긴다."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    pretty = " ".join(f'"{c}"' if (" " in c or not c) else c for c in cmd)
    log(f"RUN (cwd={cwd})\n    {pretty}\n    log -> {log_path}")
    t0 = time.time()
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(pretty + "\n\n")
        f.flush()
        p = subprocess.Popen(cmd, cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, encoding="utf-8", errors="replace",
                             env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"})
        for line in p.stdout:
            f.write(line)
            if not QUIET:
                sys.stdout.write("    | " + line)
        p.wait()
    if p.returncode != 0:
        raise SystemExit(f"[ERROR] 실패 (exit {p.returncode}). 로그 확인: {log_path}")
    log(f"done ({time.time() - t0:.0f}s)")


def copy_sessions(sessions: List[str], raw_dirs: Dict[str, Path], dst: Path, max_idx: int):
    """select_train_sessions.copy_root 와 같은 규칙으로 세션 raw/ 복사 (baseN/apneaN 은 N <= max_idx)."""
    s = pd.DataFrame({"session": sorted(raw_dirs), "inc": [k in set(sessions) for k in sorted(raw_dirs)]})
    sts.copy_root(s, "inc", raw_dirs, dst, overwrite=True, max_idx=max_idx)


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str)


# ============================================================
# 경로 (재사용 지원: --reuse_dir 를 주면 start_stage 이전 단계 결과는 거기서 읽는다)
# ============================================================

class Paths:
    def __init__(self, args):
        self.out = Path(args.outdir).resolve()
        self.reuse = Path(args.reuse_dir).resolve() if args.reuse_dir else None
        self.start_idx = STAGES.index(args.start_stage)

    def root_for(self, stage: str) -> Path:
        if self.reuse is not None and STAGES.index(stage) < self.start_idx:
            return self.reuse
        return self.out

    def folds_csv(self):
        return self.root_for("split") / "split" / "folds.csv"

    def step1_model(self, k):
        return self.root_for("step1") / f"fold{k}" / "step1_model" / MODEL_FILE

    def sweep_csv(self):
        return self.root_for("sweep") / "sweep" / "calib_sweep_all.csv"

    def labels_csv(self):
        return self.root_for("label") / "label" / "oof" / "calib_labels.csv"

    def calib_model(self, k):
        return self.root_for("calib") / f"fold{k}" / "calib_model" / "calib_classifier.joblib"

    def train_root(self):
        return self.root_for("select") / "select" / "train_data_root"

    def step3_model(self):
        return self.root_for("step3") / "step3_model" / MODEL_FILE

    def baseline_model(self):
        return self.root_for("baseline") / "baseline_model" / MODEL_FILE


# ============================================================
# 데이터 스캔 (select_train_sessions 와 같은 규칙)
# ============================================================

def scan_train_sessions(args):
    raw_dirs = sts.scan_sessions(args.data_root)
    test_sess = sts.collect_test_sessions(args.test_root)
    test_lower = {t.lower() for t in test_sess}
    test_persons = {sts.person_of(t).lower() for t in test_sess}
    train = {}
    for sess, raw in raw_dirs.items():
        if sess.lower() in test_lower or sts.person_of(sess).lower() in test_persons:
            continue                                   # final test 세션 + 같은 사람 다른 자세
        files = sts.list_raw_files(raw, args.max_idx)
        if not (set(files["base"]) & set(files["apnea"])):
            continue                                   # base/apnea pair 없음 -> 학습에 못 씀
        train[sess] = raw
    return train, test_sess


# ============================================================
# 단계별
# ============================================================

def stage_split(args, P: Paths):
    train, test_sess = scan_train_sessions(args)
    if not train:
        raise SystemExit("[ERROR] train 세션이 없습니다. --data_root / --test_root 를 확인하세요.")
    sess = sorted(train, key=str.lower)
    persons = np.array([sts.person_of(s).lower() for s in sess])
    posture = np.array([sts.posture_of(s) for s in sess])
    n_person = len(np.unique(persons))
    k = min(args.n_folds, n_person)
    if k < 2:
        raise SystemExit("[ERROR] 사람이 2명 미만이라 fold 를 나눌 수 없습니다.")
    sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=args.seed)
    fold = np.zeros(len(sess), dtype=int)
    for i, (_, te) in enumerate(sgkf.split(sess, posture, persons), start=1):
        fold[te] = i
    df = pd.DataFrame({"session": sess, "person_id": persons, "posture": posture, "fold": fold,
                       "n_pairs": [len(set(sts.list_raw_files(train[s], args.max_idx)["base"])
                                       & set(sts.list_raw_files(train[s], args.max_idx)["apnea"])) for s in sess]})
    out = P.out / "split"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "folds.csv", index=False, encoding="utf-8-sig")
    tab = df.groupby(["fold", "posture"]).size().unstack(fill_value=0)
    tab["sessions"] = tab.sum(axis=1)
    tab["persons"] = df.groupby("fold")["person_id"].nunique()
    tab["pairs"] = df.groupby("fold")["n_pairs"].sum()
    log(f"train 세션 {len(sess)}개 / 사람 {n_person}명 / final test 세션 {len(test_sess)}개 제외 -> {k}-fold\n"
        + tab.to_string())


def load_folds(P: Paths) -> pd.DataFrame:
    f = P.folds_csv()
    if not f.is_file():
        raise SystemExit(f"[ERROR] {f} 가 없습니다. split 단계부터 실행하세요.")
    return pd.read_csv(f, encoding="utf-8-sig")


def train_cmd(args, data_root: Path, outdir: Path) -> List[str]:
    script = "train_full.py" if args.trainer == "refit" else "train_code.py"
    return [sys.executable, str(HERE / script), "--data_root", str(data_root), "--outdir", str(outdir),
            "--seed", str(args.seed)] + shlex.split(args.train_args)


def stage_step1(args, P: Paths, folds: pd.DataFrame):
    raw_dirs = sts.scan_sessions(args.data_root)
    for k in sorted(folds["fold"].unique()):
        tr = folds.loc[folds["fold"] != k, "session"].tolist()
        fdir = P.out / f"fold{k}"
        root = fdir / "step1_train_root"
        log(f"[step1] fold{k}: 학습 세션 {len(tr)}개 (fold{k} 의 {int((folds['fold'] == k).sum())}개 제외)")
        copy_sessions(tr, raw_dirs, root, args.max_idx)
        run_cmd(train_cmd(args, root, fdir / "step1_model"), HERE, fdir / "logs" / "step1_train.log")
        if not args.keep_copies:
            shutil.rmtree(root, ignore_errors=True)


def stage_sweep(args, P: Paths, folds: pd.DataFrame):
    s2 = Path(args.step2_dir).resolve()
    parts = []
    for k in sorted(folds["fold"].unique()):
        te = folds.loc[folds["fold"] == k, "session"].tolist()
        model = P.step1_model(k)
        if not model.is_file():
            raise SystemExit(f"[ERROR] {model} 가 없습니다. step1 단계를 먼저 실행하세요.")
        odir = P.out / f"fold{k}" / "sweep"
        cmd = [sys.executable, str(s2 / "1_cali_sweep_test.py"),
               "--full_data_root", str(Path(args.full_data_root).resolve()),
               "--segments_data_root", str(Path(args.data_root).resolve()),
               "--model_path", str(model), "--outdir", str(odir),
               "--eval_modes", *args.sweep_modes,
               "--beat_module", str(s2 / "beat_accuracy_real_test.py"),
               "--chunk_module", str(s2 / "chunk_accuracy_real_test.py"),
               "--sos_module", str(s2 / "sos_segment_accuracy_real_test.py"),
               "--subjects", *te]
        if args.sweep_bases:
            cmd += ["--only_bases", *args.sweep_bases]
        if not args.sweep_plots:
            cmd += ["--no_plot", "--no_details"]
        log(f"[sweep] fold{k}: fold{k} 모델로 fold{k} 세션 {len(te)}개 sweep (OOF)")
        run_cmd(cmd, s2, P.out / f"fold{k}" / "logs" / "sweep.log")
        df = pd.read_csv(odir / "calib_sweep_all.csv", encoding="utf-8-sig")
        df.insert(0, "oof_fold", k)
        parts.append(df)
    allp = pd.concat(parts, ignore_index=True)
    out = P.out / "sweep"
    out.mkdir(parents=True, exist_ok=True)
    allp.to_csv(out / "calib_sweep_all.csv", index=False, encoding="utf-8-sig")
    n_sess = allp["subject"].nunique() if len(allp) else 0
    log(f"[sweep] OOF calib 후보 {len(allp)}개 (세션 {n_sess}/{len(folds)}) -> {out / 'calib_sweep_all.csv'}")
    miss = sorted(set(folds["session"]) - set(allp["subject"]))
    if miss:
        log(f"[sweep] 원본 녹화 매칭 실패 / 평가 불가로 라벨이 없는 세션 {len(miss)}개 "
            f"(calib 학습에서만 빠지고 select 판정은 그대로 받음): {miss}")


def stage_label(args, P: Paths):
    s2 = Path(args.step2_dir).resolve()
    sweep = P.sweep_csv()
    cmd = [sys.executable, str(s2 / "2_cali_label.py"), "--sweep_csv", str(sweep), "--tags", "oof",
           "--metric", args.label_metric, "--label_rule", args.label_rule,
           "--outdir", str(P.out / "label")] + shlex.split(args.label_args)
    run_cmd(cmd, s2, P.out / "label" / "label.log")


def stage_calib(args, P: Paths, folds: pd.DataFrame):
    s2 = Path(args.step2_dir).resolve()
    lab = pd.read_csv(P.labels_csv(), encoding="utf-8-sig")
    fold_of = dict(zip(folds["session"], folds["fold"]))
    lab["oof_fold_split"] = lab["subject"].map(fold_of)
    rows = []
    for k in sorted(folds["fold"].unique()):
        fdir = P.out / f"fold{k}" / "calib_model"
        fdir.mkdir(parents=True, exist_ok=True)
        tr = lab[(lab["oof_fold_split"] != k) & lab["oof_fold_split"].notna()]
        tr_csv = fdir / "labels_train.csv"
        tr.to_csv(tr_csv, index=False, encoding="utf-8-sig")
        vc = tr[args.label_col].astype(str).str.lower().value_counts()
        log(f"[calib] fold{k}: 라벨 good {vc.get('good', 0)} / bad {vc.get('bad', 0)} "
            f"(fold{k} 세션 라벨 제외)")
        cmd = [sys.executable, str(s2 / "4_train_calib_classifier.py"), "--labels_csv", str(tr_csv),
               "--label_col", args.label_col, "--segments_data_root", str(Path(args.data_root).resolve()),
               "--test_module", str(s2 / "beat_accuracy_real_test.py"), "--outdir", str(fdir)]
        cmd += shlex.split(args.calib_args)
        run_cmd(cmd, s2, P.out / f"fold{k}" / "logs" / "calib_train.log")
        b = joblib.load(fdir / "calib_classifier.joblib")
        rows.append({"fold": int(k), "threshold": b["threshold"], "C": b["C"], "n_good": b["n_good"],
                     "n_bad": b["n_bad"], "n_persons": b["n_persons"]})
    pd.DataFrame(rows).to_csv(P.out / "calib_folds_summary.csv", index=False, encoding="utf-8-sig")
    log("[calib] fold 별 calib 모델\n" + pd.DataFrame(rows).to_string(index=False))


def stage_calib_final(args, P: Paths, folds: pd.DataFrame):
    """OOF 라벨 전체(train 세션 전부)로 최종 calib 모델 1개. select 에는 쓰지 않는다 (자기 채점 방지)."""
    s2 = Path(args.step2_dir).resolve()
    lab = pd.read_csv(P.labels_csv(), encoding="utf-8-sig")
    lab = lab[lab["subject"].isin(set(folds["session"]))]
    out = P.out / "calib_final_model"
    out.mkdir(parents=True, exist_ok=True)
    lab_csv = out / "labels_all.csv"
    lab.to_csv(lab_csv, index=False, encoding="utf-8-sig")
    vc = lab[args.label_col].astype(str).str.lower().value_counts()
    log(f"[calib_final] 전체 라벨 good {vc.get('good', 0)} / bad {vc.get('bad', 0)}")
    cmd = [sys.executable, str(s2 / "4_train_calib_classifier.py"), "--labels_csv", str(lab_csv),
           "--label_col", args.label_col, "--segments_data_root", str(Path(args.data_root).resolve()),
           "--test_module", str(s2 / "beat_accuracy_real_test.py"), "--outdir", str(out)]
    cmd += shlex.split(args.calib_args)
    run_cmd(cmd, s2, P.out / "logs" / "calib_final_train.log")
    b = joblib.load(out / "calib_classifier.joblib")
    log(f"[calib_final] threshold {b['threshold']:.2f}, C={b['C']}, 사람 {b['n_persons']}명 -> {out}")


def stage_select(args, P: Paths, folds: pd.DataFrame):
    """select_train_sessions.main 과 같은 판정/규칙. 차이: 세션마다 '그 세션을 안 본' fold calib 모델로 판정."""
    s2 = Path(args.step2_dir).resolve()
    cf = sts.load_module(str(HERE / "calib_features.py"), "calib_features")
    feat_mod = cf.load_module(str(s2 / "beat_accuracy_real_test.py"))
    fs = float(getattr(feat_mod, "FS", 25.0))
    raw_dirs = sts.scan_sessions(args.data_root)
    out = P.out / "select"
    out.mkdir(parents=True, exist_ok=True)

    bundles, thrs = {}, {}
    for k in sorted(folds["fold"].unique()):
        k = int(k)
        bundles[k] = joblib.load(P.calib_model(k))
        thrs[k] = float(bundles[k]["threshold"])
    thr_rule = float(np.median(list(thrs.values())))     # threshold 규칙(참고용)에만 쓰임. hybrid 는 0.45 / 30% 사용

    cand_rows, sess_rows = [], []
    for i, r in enumerate(folds.itertuples(), 1):
        sess, k = r.session, int(r.fold)
        files = sts.list_raw_files(raw_dirs[sess], args.max_idx)
        pairs = sorted(set(files["base"]) & set(files["apnea"]))
        cands = [(f.stem.lower(), f) for f in files["cali"]]
        cands += [(f"base{n}", files["base"][n]) for n in sorted(files["base"])]
        recs = []
        for cname, path in cands:
            rec = sts.judge_file(path, cf, feat_mod, bundles[k], thrs[k], fs, args.calib_seconds)
            rec.update({"session": sess, "cand": cname, "file": str(path), "oof_fold": k})
            recs.append(rec)
        cdf = pd.DataFrame(recs) if recs else pd.DataFrame(columns=["cand", "p_good"])
        cand_rows += recs
        sc = sts.session_scores(cdf, thrs[k])
        sess_rows.append({"session": sess, "person_id": sts.person_of(sess), "name": sts.name_of(sess),
                          "posture": sts.posture_of(sess), "oof_fold": k, "has_cali": bool(files["cali"]),
                          "n_base": len(files["base"]), "n_apnea": len(files["apnea"]), "n_pairs": len(pairs),
                          **sc})
        med = sc["p_good_median"]
        print(f"  [{i:3d}/{len(folds)}] fold{k} {sess:<16} 후보 {sc['n_judged']}/{sc['n_cand']}  "
              + (f"median p_good={med:.3f}" if np.isfinite(med) else "판정불가"), flush=True)

    s = pd.DataFrame(sess_rows)
    s = sts.apply_rules(s, thr_rule, "median", args.drop_frac, args.hybrid_min_score_l, args.hybrid_drop_frac_s)
    unj = ~np.isfinite(s["score"]).to_numpy(bool)
    for rr in sts.RULES:
        s[f"include_{rr}"] = sts.finalize_rule(s, rr, unj, args.unjudgeable)
    s["include"] = s[f"include_{args.rule}"]

    pd.DataFrame(cand_rows).to_csv(out / "candidates.csv", index=False, encoding="utf-8-sig")
    s.sort_values(["posture", "score"], ascending=[True, False]).to_csv(out / "sessions.csv", index=False,
                                                                       encoding="utf-8-sig")
    for rr in sts.RULES:
        (out / f"train_sessions_{rr}.txt").write_text(
            "\n".join(s.loc[s[f"include_{rr}"], "session"]) + "\n", encoding="utf-8")
    (out / "train_sessions.txt").write_text("\n".join(s.loc[s["include"], "session"]) + "\n", encoding="utf-8")
    tabs = {rr: sts.stats_table(s, f"include_{rr}") for rr in sts.RULES}
    comp = pd.concat([tb.assign(rule=rr, final=(rr == args.rule)) for rr, tb in tabs.items()], ignore_index=True)
    comp.to_csv(out / "rule_comparison.csv", index=False, encoding="utf-8-sig")
    write_json(out / "summary.json", {"rule": args.rule, "fold_thresholds": thrs, "threshold_rule_median": thr_rule,
                                      "n_sessions": int(len(s)), "n_unjudgeable": int(unj.sum()),
                                      "kept_sessions": s.loc[s["include"], "session"].tolist()})
    if not args.no_select_plot:
        sts.make_plots(s, pd.DataFrame(cand_rows), thr_rule, argparse.Namespace(**vars(args), agg="median"), out)
    sts.copy_root(s, "include", raw_dirs, out / "train_data_root", overwrite=True, max_idx=args.max_idx)
    log(f"[select] 규칙={args.rule}, 판정불가 {int(unj.sum())}개 ({args.unjudgeable})\n"
        + tabs[args.rule].to_string(index=False))


def stage_step3(args, P: Paths):
    root = P.train_root()
    run_cmd(train_cmd(args, root, P.out / "step3_model"), HERE, P.out / "logs" / "step3_train.log")


def stage_baseline(args, P: Paths, folds: pd.DataFrame):
    raw_dirs = sts.scan_sessions(args.data_root)
    root = P.out / "baseline_train_root"
    copy_sessions(folds["session"].tolist(), raw_dirs, root, args.max_idx)
    run_cmd(train_cmd(args, root, P.out / "baseline_model"), HERE, P.out / "logs" / "baseline_train.log")
    if not args.keep_copies:
        shutil.rmtree(root, ignore_errors=True)


def stage_compare(args, P: Paths):
    models = []
    if args.step1_model:
        models.append(f"step1={Path(args.step1_model).resolve()}")
    if args.with_baseline and P.baseline_model().is_file():
        models.append(f"train_all={P.baseline_model()}")
    models.append(f"oof_{args.rule}={P.step3_model()}")
    if len(models) < 2:
        log("[compare] 비교할 모델이 2개 미만이라 건너뜀 (--step1_model 또는 --with_baseline 필요)")
        return
    cmd = [sys.executable, str(HERE / "compare_models.py"), "--test_root", str(Path(args.test_root).resolve()),
           "--gt_root", str(Path(args.data_root).resolve()), "--outdir", str(P.out / "compare")]
    for m in models:
        cmd += ["--model", m]
    cmd += shlex.split(args.compare_args)
    run_cmd(cmd, HERE, P.out / "logs" / "compare.log")


# ============================================================
# main
# ============================================================

QUIET = False


def main():
    global QUIET
    ap = argparse.ArgumentParser(description="Group K-Fold OOF 기반 Step1 -> Step2 -> Step3 통합 실행")
    # 경로
    ap.add_argument("--data_root", required=True, help="전체 조각 데이터 폴더 (<session>/raw/{cali,baseN,apneaN}.csv)")
    ap.add_argument("--full_data_root", required=True, help="원본 연속 녹화 폴더 (<session>/*_ppg_green*.csv)")
    ap.add_argument("--test_root", required=True, help="final_test_data 폴더 (이 사람들은 모든 단계에서 제외)")
    ap.add_argument("--step2_dir", default=str(HERE.parent / "step2_calib_model"), help="step2_calib_model 폴더")
    ap.add_argument("--step1_model", default=None, help="비교 기준 step1 모델 .pt (compare 단계)")
    ap.add_argument("--outdir", required=True, help="이번 실행 결과 폴더 (시도마다 다르게)")
    ap.add_argument("--reuse_dir", default=None,
                    help="start_stage 이전 단계 결과를 이 폴더(이전 실행 outdir)에서 가져옴")
    # 단계
    ap.add_argument("--start_stage", choices=STAGES, default="split")
    ap.add_argument("--stop_stage", choices=STAGES, default="compare")
    ap.add_argument("--with_baseline", action="store_true", help="선별 없이 train 전체로 학습한 모델도 만들어 비교")
    # 분할
    ap.add_argument("--n_folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42, help="fold 분할 + train_code.py --seed")
    ap.add_argument("--max_idx", type=int, default=3, help="baseN/apneaN 중 N <= max_idx 만 사용 (기존과 동일)")
    # step1 / step3 학습
    ap.add_argument("--trainer", choices=["refit", "cv_best"], default="refit",
                    help="refit: train_full.py (CV 로 epoch/threshold 정한 뒤 데이터 100%% 재학습해 저장) / "
                         "cv_best: train_code.py 그대로 (CV fold 중 val F1 최고 모델 저장)")
    ap.add_argument("--train_args", default="", help='train_code.py 에 그대로 넘길 인자. 예: "--epochs 30 --lr 5e-4"')
    # sweep / label
    ap.add_argument("--sweep_modes", nargs="+", default=["beat", "chunk"], choices=["beat", "chunk", "sos"])
    ap.add_argument("--sweep_bases", nargs="*", default=["base1", "base2", "base3"],
                    help="calibration 후보로 쓸 base (기본 base1~3 = max_idx 3 과 같음). 빈 값이면 전부")
    ap.add_argument("--sweep_plots", action="store_true", help="sweep 그림/상세 csv 저장 (느림)")
    ap.add_argument("--label_metric", default="chunk_bal_acc")
    ap.add_argument("--label_rule", default="absolute", choices=["consensus", "absolute", "relative", "either_bad"])
    ap.add_argument("--label_args", default="", help="2_cali_label.py 에 그대로 넘길 추가 인자")
    # calib
    ap.add_argument("--label_col", default="final_label")
    ap.add_argument("--calib_args", default="", help="4_train_calib_classifier.py 에 그대로 넘길 추가 인자")
    # select (select_train_sessions.py 기본값과 동일)
    ap.add_argument("--rule", choices=["threshold", "posture_q", "hybrid"], default="hybrid")
    ap.add_argument("--calib_seconds", type=float, default=90.0)
    ap.add_argument("--drop_frac", type=float, default=0.3)
    ap.add_argument("--hybrid_min_score_l", type=float, default=0.45)
    ap.add_argument("--hybrid_drop_frac_s", type=float, default=0.3)
    ap.add_argument("--unjudgeable", choices=["keep", "exclude"], default="keep")
    ap.add_argument("--no_select_plot", action="store_true", help="select 그림(select/plots/) 저장 안 함")
    # compare
    ap.add_argument("--compare_args", default="", help="compare_models.py 에 그대로 넘길 추가 인자")
    # 기타
    ap.add_argument("--keep_copies", action="store_true", help="fold 별 학습용 복사 폴더를 지우지 않음")
    ap.add_argument("--quiet", action="store_true", help="하위 스크립트 출력은 log 파일에만")
    args = ap.parse_args()
    QUIET = args.quiet

    P = Paths(args)
    P.out.mkdir(parents=True, exist_ok=True)
    i0, i1 = STAGES.index(args.start_stage), STAGES.index(args.stop_stage)
    todo = [s for s in STAGES[i0:i1 + 1] if s != "baseline" or args.with_baseline]
    write_json(P.out / f"run_config_{time.strftime('%Y%m%d_%H%M%S')}.json", {"args": vars(args), "stages": todo})
    log(f"outdir={P.out}  stages={todo}" + (f"  (이전 단계는 {P.reuse} 에서 재사용)" if P.reuse else ""))

    t0 = time.time()
    for st in todo:
        log(f"========== {st} ==========")
        if st == "split":
            stage_split(args, P)
            continue
        folds = load_folds(P)
        if st == "step1":
            stage_step1(args, P, folds)
        elif st == "sweep":
            stage_sweep(args, P, folds)
        elif st == "label":
            stage_label(args, P)
        elif st == "calib":
            stage_calib(args, P, folds)
        elif st == "calib_final":
            stage_calib_final(args, P, folds)
        elif st == "select":
            stage_select(args, P, folds)
        elif st == "step3":
            stage_step3(args, P)
        elif st == "baseline":
            stage_baseline(args, P, folds)
        elif st == "compare":
            stage_compare(args, P)
    log(f"전체 완료 ({(time.time() - t0) / 60:.1f}분) -> {P.out}")


if __name__ == "__main__":
    main()