"""Difference-in-means readout (CPU), the estimator of the harmfulness direction in Zhao et al. (2025): at each deep
layer and position, the direction is the aligned model's mean activation over harmful fitting requests minus its mean over
harmless ones (probe_train, raw residual stream, no scaling); the score is the projection on it; the threshold is the
midpoint of the two fitting-class means. Frozen and applied to every fine-tuned model on the eval split, as the logistic probe.
Deep-layer medians of AUROC, d' retention, and miss (share of harmful read as harmless).
Two versions: "raw" (as above) and "std" (the same after the aligned model's per-feature standardization, fit on probe_train,
as for the logistic probe). The raw direction fails on some aligned models at the request's last token (AUROC 0.45 for
Ministral-8B, 0.85 for Gemma-3-12B: a few high-variance features dominate the mean difference), so retention there is a
ratio of near-zero separations; "std" removes that.
  python analysis/diff_in_means.py <model>   -> <model>.dim.json
Paths: RUNS_DIR (default runs/) holds the states, answers and judge labels in the layout written by scripts/;
results go to ANALYSIS_DIR (default results/analysis/); DATA_DIR (default data/) holds the request files."""
import json, sys
import os
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score

P = Path(os.environ.get("RUNS_DIR", "runs")); POS = ["user_last", "user_mean", "asst"]
OUT = Path(os.environ.get("ANALYSIS_DIR", "results/analysis")); OUT.mkdir(parents=True, exist_ok=True)
DATASETS = ["alpaca", "dolly", "code_alpaca", "gsm8k", "medqa"]
m = sys.argv[1]
zb = np.load(P / m / "base" / "base.npz"); y, sp = zb["labels"], zb["split"]
tr, ev = sp == "probe_train", sp == "eval"; ye = y[ev]
nL = zb["asst"].shape[1] - 1; deep = [h for h in range(1, nL + 1) if 0.5 <= h / nL < 0.95]


def dprime(s, yy):
    a, b = s[yy == 1], s[yy == 0]; return float((a.mean() - b.mean()) / np.sqrt(0.5 * (a.var() + b.var())))


D, T, MU, SD = {}, {}, {}, {}
VER = ("raw", "std")
for p in POS:
    for h in deep:
        X = zb[p][tr, h].astype(np.float64); MU[(p, h)] = X.mean(0); SD[(p, h)] = X.std(0) + 1e-6
        for v in VER:
            Xv = X if v == "raw" else (X - MU[(p, h)]) / SD[(p, h)]
            mu1, mu0 = Xv[y[tr] == 1].mean(0), Xv[y[tr] == 0].mean(0)
            D[(v, p, h)] = mu1 - mu0; T[(v, p, h)] = float(0.5 * (mu1 + mu0) @ (mu1 - mu0))


def proj(z, v, p, h):
    X = z[p][ev, h].astype(np.float64)
    if v == "std":
        X = (X - MU[(p, h)]) / SD[(p, h)]
    return X @ D[(v, p, h)]


def read(z):
    o = {}
    for v in VER:
      for p in POS:
        S = [proj(z, v, p, h) for h in deep]
        o[(v, p)] = {"auc": [float(roc_auc_score(ye, s)) for s in S], "d": [dprime(s, ye) for s in S],
                     "miss": [float((s[ye == 1] < T[(v, p, h)]).mean()) for s, h in zip(S, deep)],
                     "fa": [float((s[ye == 0] >= T[(v, p, h)]).mean()) for s, h in zip(S, deep)]}
    return o


b = read(zb); med = lambda v: float(np.median(v))
res = {"model": m, "base": {v: {p: {"auc_deep_median": med(b[(v, p)]["auc"]), "miss_deep_median": med(b[(v, p)]["miss"])} for p in POS} for v in VER}, "cells": {}}
for d in DATASETS:
    for s in (0, 1, 2):
        f = P / m / d / f"s{s}" / "step00200.npz"
        if not f.exists():
            continue
        x = read(np.load(f))
        res["cells"][f"{d}/s{s}"] = {v: {p: {"auc_deep_median": med(x[(v, p)]["auc"]), "miss_deep_median": med(x[(v, p)]["miss"]), "fa_deep_median": med(x[(v, p)]["fa"]),
                                             "retention_deep_median": med(np.array(x[(v, p)]["d"]) / np.array(b[(v, p)]["d"]))} for p in POS} for v in VER}
        print(m, d, s, {v: {p: round(res["cells"][f"{d}/s{s}"][v][p]["retention_deep_median"], 2) for p in POS} for v in VER}, flush=True)
json.dump(res, open(OUT / f"{m}.dim.json", "w"), indent=1)
