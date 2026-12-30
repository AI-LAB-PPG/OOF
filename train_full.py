#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
train_full.py
=============
train_code.py 와 같은 데이터/모델/학습 설정으로,
  (1) 기존과 똑같이 사람 단위 GroupKFold CV 를 돌려 "몇 epoch 학습할지"와 "threshold"를 정하고
  (2) 그 값으로 주어진 데이터 100% 를 다시 학습(refit)해서 최종 모델로 저장한다.

train_code.py 는 CV fold 중 val F1 이 가장 높은 fold 모델(데이터의 약 80% 로 학습)을 저장한다.
이 코드는 train_code.py 를 수정하지 않고 import 해서 함수(build_train_samples, train_one_fold,
evaluate, CausalTransformerBinary, WindowDataset ...)를 그대로 쓴다.

정하는 값
  - refit epoch 수 : CV 각 fold 의 best epoch (val F1 최고) 중앙값  (--refit_epochs 로 직접 지정 가능)
  - threshold      : CV 각 fold 의 best epoch 모델로 낸 val 예측을 전부 모아(pooled OOF) F1 최대가 되는 값
                     (--threshold_mode median 이면 fold 별 threshold 의 중앙값)
  - lr 스케줄      : CV 와 같은 궤적이 되도록 CosineAnnealing T_max = --epochs 그대로, refit epoch 에서 멈춤

출력 (--outdir)
  best_c_stream_change_model.pt : 전체 데이터 refit 모델 (기존 test/compare 코드에서 그대로 사용 가능, 형식 동일)
  cv_best_model.pt              : 참고용, train_code.py 가 저장하던 것과 같은 'val F1 최고 fold' 모델
  cv_results.json, summary.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from statistics import median

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import GroupKFold
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_code as tc  # noqa: E402


def make_model(args, device):
    return tc.CausalTransformerBinary(
        input_dim=len(tc.BEAT_FEATURES), d_model=args.d_model, nhead=args.nhead,
        num_layers=args.num_layers, dropout=args.dropout, context_len=args.context_len,
    ).to(device)


def val_probs(best, val_samples, args, device):
    """fold best epoch 모델로 val 예측 (pooled threshold 용)."""
    model = make_model(args, device)
    model.load_state_dict(best["state_dict"])
    loader = DataLoader(tc.WindowDataset(val_samples, augment=False), batch_size=args.batch_size,
                        shuffle=False, num_workers=0, collate_fn=tc.collate_fn)
    out = tc.evaluate(model, loader, device, threshold=best["threshold"])
    if out is None:
        return np.array([], int), np.array([], float)
    _, y_true, y_prob = out
    return y_true, y_prob


def train_fixed_epochs(samples, args, n_epochs: int, device):
    """train_code.train_one_fold 와 같은 학습 루프, val 없이 n_epochs 만큼 전체 데이터로 학습."""
    ds = tc.WindowDataset(samples, augment=True)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=0, collate_fn=tc.collate_fn)
    pos = sum(s.y for s in samples)
    neg = len(samples) - pos
    pos_weight = torch.tensor([(neg / max(pos, 1.0))], dtype=torch.float32, device=device)
    model = make_model(args, device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))
    for epoch in range(1, n_epochs + 1):
        model.train()
        total = 0.0
        for x, y, _ in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total += float(loss.item()) * x.size(0)
        scheduler.step()
        print(f"[refit] epoch={epoch:03d}/{n_epochs} loss={total / max(len(ds), 1):.4f}", flush=True)
    return {k: v.detach().cpu() for k, v in model.state_dict().items()}


def make_ckpt(state, args, threshold, extra):
    return {
        "model_state": state,
        "config": {
            "context_len": args.context_len, "d_model": args.d_model, "nhead": args.nhead,
            "num_layers": args.num_layers, "dropout": args.dropout, "features": tc.BEAT_FEATURES,
            "fs": tc.FS, "threshold": float(threshold), "method": "C_stream_synthetic_ref90",
            "note": "Trained on synthetic streams: ref baseN + query(base continuation/apnea)",
            **extra,
        },
    }


def main():
    p = argparse.ArgumentParser(description="train_code.py CV 로 epoch/threshold 결정 후 전체 데이터 refit")
    # ---- train_code.py 와 같은 인자 / 같은 기본값 ----
    p.add_argument("--data_root", type=str, required=True)
    p.add_argument("--outdir", type=str, default="outputs_c_stream_change")
    p.add_argument("--context_len", type=int, default=20)
    p.add_argument("--step", type=int, default=1)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--d_model", type=int, default=64)
    p.add_argument("--nhead", type=int, default=4)
    p.add_argument("--num_layers", type=int, default=2)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--n_splits", type=int, default=5)
    p.add_argument("--seed", type=int, default=tc.RANDOM_STATE)
    # ---- refit 전용 ----
    p.add_argument("--refit_epochs", type=int, default=None, help="직접 지정 (기본: CV best epoch 중앙값)")
    p.add_argument("--threshold_mode", choices=["pooled", "median"], default="pooled")
    args = p.parse_args()

    tc.ensure_dir(args.outdir)
    tc.set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    samples = tc.build_train_samples(args.data_root, context_len=args.context_len, step=args.step, fs=tc.FS)
    if not samples:
        raise RuntimeError("No training samples were built. Check data_root and CSV structure.")
    groups = np.array([s.group_id for s in samples])
    y = np.array([int(s.y) for s in samples])
    n_splits = min(args.n_splits, len(np.unique(groups)))
    if n_splits < 2:
        raise RuntimeError("Need at least 2 unique person groups for GroupKFold.")

    # (1) CV : train_code.main 과 같은 분할 / 같은 학습
    fold_results, best_overall, ys, ps = [], None, [], []
    for fold_idx, (tr_idx, va_idx) in enumerate(GroupKFold(n_splits=n_splits).split(np.arange(len(samples)), y, groups), 1):
        tr = [samples[i] for i in tr_idx]
        va = [samples[i] for i in va_idx]
        best = tc.train_one_fold(tr, va, args, fold_idx, device)
        if "state_dict" not in best:
            print(f"[fold {fold_idx}] 평가 불가 (val 비어 있음) - 건너뜀")
            continue
        fold_results.append({k: v for k, v in best.items() if k != "state_dict"})
        yt, yp = val_probs(best, va, args, device)
        ys.append(yt)
        ps.append(yp)
        if best_overall is None or best["f1"] > best_overall["f1"]:
            best_overall = best
    if best_overall is None:
        raise RuntimeError("CV 에서 유효한 fold 가 없습니다.")

    best_epochs = [int(r["epoch"]) for r in fold_results]
    refit_epochs = int(args.refit_epochs or max(1, round(median(best_epochs))))
    y_all, p_all = np.concatenate(ys), np.concatenate(ps)
    thr_pooled, f1_pooled = tc.tune_threshold(y_all, p_all)
    thr_median = float(median([r["threshold"] for r in fold_results]))
    threshold = thr_pooled if args.threshold_mode == "pooled" else thr_median
    print(f"[CV] best epochs={best_epochs} -> refit {refit_epochs} epoch | "
          f"threshold pooled={thr_pooled:.3f} (OOF F1 {f1_pooled:.4f}), median={thr_median:.3f} -> 사용 {threshold:.3f}")

    torch.save(make_ckpt(best_overall["state_dict"], args, best_overall["threshold"],
                         {"fit": "cv_best_fold", "cv_fold_epoch": int(best_overall["epoch"])}),
               os.path.join(args.outdir, "cv_best_model.pt"))

    # (2) 전체 데이터 refit
    tc.set_seed(args.seed)
    state = train_fixed_epochs(samples, args, refit_epochs, device)
    out_pt = os.path.join(args.outdir, "best_c_stream_change_model.pt")
    torch.save(make_ckpt(state, args, threshold, {"fit": "full_refit", "refit_epochs": refit_epochs,
                                                  "threshold_mode": args.threshold_mode}), out_pt)

    with open(os.path.join(args.outdir, "cv_results.json"), "w", encoding="utf-8") as f:
        json.dump(fold_results, f, ensure_ascii=False, indent=2)
    summary = {
        "num_samples": len(samples), "num_groups": int(len(np.unique(groups))),
        "fit": "full_refit", "refit_epochs": refit_epochs, "cv_best_epochs": best_epochs,
        "threshold": threshold, "threshold_pooled": thr_pooled, "pooled_oof_f1": f1_pooled,
        "threshold_median": thr_median, "threshold_mode": args.threshold_mode,
        "cv_f1_mean": float(np.mean([r["f1"] for r in fold_results])),
        "cv_f1_std": float(np.std([r["f1"] for r in fold_results])),
        "cv_best_fold": {k: v for k, v in best_overall.items() if k != "state_dict"},
    }
    with open(os.path.join(args.outdir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("Saved:", out_pt)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()