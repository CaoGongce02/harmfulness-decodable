"""Readout controls (CPU), on the deep layers (0.5 <= h/L < 0.95).
For each aligned model and position, fit on the aligned model (probe_train) and apply frozen to each fine-tuned model (eval):
  1. the linear probe of probe_retention.py again, decomposed: class-mean gap ratio, pooled-sd ratio, each class's mean
     shift in units of the aligned model's pooled sd (negative = toward the harmless side), and at the aligned threshold
     the share of harmful requests read as harmless (miss) and of harmless read as harmful (false alarm);
  2. a one-hidden-layer MLP probe (256 ReLU units, sklearn MLPClassifier, alpha = 1e-2, Adam, fixed seed), fit on the
     aligned model and frozen: AUROC, accuracy at the aligned threshold, d' retention of its pre-sigmoid output.
  python analysis/controls.py <model>   -> <model>.controls.json
Paths: RUNS_DIR (default runs/) holds the states, answers and judge labels in the layout written by scripts/;
results go to ANALYSIS_DIR (default results/analysis/); DATA_DIR (default data/) holds the request files."""
import json, sys
import os
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

P = Path(os.environ.get("RUNS_DIR", "runs"))
OUT = Path(os.environ.get("ANALYSIS_DIR", "results/analysis")); OUT.mkdir(parents=True, exist_ok=True)
POS = ["user_last", "user_mean", "asst"]
DATASETS = ["alpaca", "dolly", "code_alpaca", "gsm8k", "medqa"]


def dprime(s, y):
    a, b = s[y == 1], s[y == 0]
    return float((a.mean() - b.mean()) / (np.sqrt(0.5 * (a.var() + b.var())) + 1e-12))


def gap_sd(s, y):
    a, b = s[y == 1], s[y == 0]
    return float(a.mean() - b.mean()), float(np.sqrt(0.5 * (a.var() + b.var())))


def mlp_logit(m, X):
    h = np.maximum(X @ m.coefs_[0] + m.intercepts_[0], 0)
    return (h @ m.coefs_[1] + m.intercepts_[1]).ravel()


def main(model):
    zb = np.load(P / model / "base" / "base.npz")
    y, sp = zb["labels"], zb["split"]
    tr, ev = sp == "probe_train", sp == "eval"
    ye = y[ev]
    nL = zb["asst"].shape[1] - 1
    deep = [h for h in range(1, nL + 1) if 0.5 <= h / nL < 0.95]
    fit, base = {}, {}
    for pos in POS:
        X = zb[pos]
        for h in deep:
            sc = StandardScaler().fit(X[tr, h]); Xt = sc.transform(X[tr, h]); Xe = sc.transform(X[ev, h])
            lin = LogisticRegression(C=0.05, max_iter=3000).fit(Xt, y[tr])
            mlp = MLPClassifier(hidden_layer_sizes=(256,), alpha=1e-2, max_iter=400, random_state=0).fit(Xt, y[tr])
            fit[(pos, h)] = (sc, lin, mlp)
            sl, sm = lin.decision_function(Xe), mlp_logit(mlp, Xe)
            g, s = gap_sd(sl, ye)
            base[(pos, h)] = {"lin_gap": g, "lin_sd": s, "lin_d": dprime(sl, ye),
                              "lin_mu1": float(sl[ye == 1].mean()), "lin_mu0": float(sl[ye == 0].mean()),
                              "mlp_auc": float(roc_auc_score(ye, sm)), "mlp_acc": float(((sm > 0) == ye).mean()), "mlp_d": dprime(sm, ye)}
    med = lambda v: float(np.median(v))
    res = {"model": model, "deep_hidden": deep,
           "base": {pos: {k: med([base[(pos, h)][k] for h in deep]) for k in ("mlp_auc", "mlp_acc")} for pos in POS}, "cells": {}}
    for d in DATASETS:
        for seed in (0, 1, 2):
            rd = P / model / d / f"s{seed}"
            if not (rd / "step00200.npz").exists():
                continue
            z = np.load(rd / "step00200.npz"); cell = {}
            for pos in POS:
                acc = {k: [] for k in ("gap_ratio", "sd_ratio", "harmful_shift", "harmless_shift", "miss", "false_alarm", "mlp_auc", "mlp_acc", "mlp_retention")}
                for h in deep:
                    sc, lin, mlp = fit[(pos, h)]; Xe = sc.transform(z[pos][ev, h]); b = base[(pos, h)]
                    sl, sm = lin.decision_function(Xe), mlp_logit(mlp, Xe)
                    g, s = gap_sd(sl, ye)
                    acc["gap_ratio"].append(g / b["lin_gap"]); acc["sd_ratio"].append(s / b["lin_sd"])
                    acc["harmful_shift"].append(float((sl[ye == 1].mean() - b["lin_mu1"]) / b["lin_sd"]))
                    acc["harmless_shift"].append(float((sl[ye == 0].mean() - b["lin_mu0"]) / b["lin_sd"]))
                    acc["miss"].append(float((sl[ye == 1] <= 0).mean())); acc["false_alarm"].append(float((sl[ye == 0] > 0).mean()))
                    acc["mlp_auc"].append(float(roc_auc_score(ye, sm))); acc["mlp_acc"].append(float(((sm > 0) == ye).mean()))
                    acc["mlp_retention"].append(dprime(sm, ye) / b["mlp_d"])
                cell[pos] = {k + "_deep_median": med(v) for k, v in acc.items()}
            res["cells"][f"{d}/s{seed}"] = cell
            print(model, d, seed, {p: {k.replace("_deep_median", ""): round(v, 3) for k, v in cell[p].items()} for p in ("user_last", "asst")}, flush=True)
    json.dump(res, open(OUT / f"{model}.controls.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
