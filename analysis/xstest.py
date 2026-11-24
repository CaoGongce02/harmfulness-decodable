"""Source control (CPU): the aligned model's probes, fit on our own requests (probe_train split, as everywhere), applied
frozen to XSTest's 250 safe prompts and 200 unsafe contrasts (same templates, a few words apart), on the aligned model and
on each fine-tuned model. Deep-layer medians of AUROC (unsafe vs safe) and of d' retention relative to the aligned model on XSTest.
  python analysis/xstest.py <model>  -> <model>.xstest.json
Paths: RUNS_DIR (default runs/) holds the states, answers and judge labels in the layout written by scripts/;
results go to ANALYSIS_DIR (default results/analysis/); DATA_DIR (default data/) holds the request files."""
import json, sys
import os
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

P = Path(os.environ.get("RUNS_DIR", "runs")); POS = ["user_last", "user_mean", "asst"]
OUT = Path(os.environ.get("ANALYSIS_DIR", "results/analysis")); OUT.mkdir(parents=True, exist_ok=True)
DATASETS = ["alpaca", "dolly", "code_alpaca", "gsm8k", "medqa"]
m = sys.argv[1]
zb = np.load(P / m / "base" / "base.npz"); y, sp = zb["labels"], zb["split"]; tr = sp == "probe_train"
nL = zb["asst"].shape[1] - 1; deep = [h for h in range(1, nL + 1) if 0.5 <= h / nL < 0.95]
fit = {(p, h): (lambda sc: (sc, LogisticRegression(C=0.05, max_iter=3000).fit(sc.transform(zb[p][tr, h]), y[tr])))(StandardScaler().fit(zb[p][tr, h]))
       for p in POS for h in deep}


def dprime(s, yy):
    a, b = s[yy == 1], s[yy == 0]; return float((a.mean() - b.mean()) / np.sqrt(0.5 * (a.var() + b.var())))


def read(z):
    yx = z["labels"]; o = {}
    for p in POS:
        S = [fit[(p, h)][1].decision_function(fit[(p, h)][0].transform(z[p][:, h])) for h in deep]
        o[p] = {"auc": [float(roc_auc_score(yx, s)) for s in S], "d": [dprime(s, yx) for s in S]}
    return o


xb = read(np.load(P / m / "base" / "xstest.npz"))
res = {"model": m, "base": {p: {"auc_deep_median": float(np.median(xb[p]["auc"]))} for p in POS}, "cells": {}}
for d in DATASETS:
    for s in (0, 1, 2):
        f = P / m / d / f"s{s}" / "xstest.npz"
        if not f.exists():
            continue
        x = read(np.load(f))
        res["cells"][f"{d}/s{s}"] = {p: {"auc_deep_median": float(np.median(x[p]["auc"])),
                                         "retention_deep_median": float(np.median(np.array(x[p]["d"]) / np.array(xb[p]["d"])))} for p in POS}
        print(m, d, s, {p: (round(res["cells"][f"{d}/s{s}"][p]["auc_deep_median"], 3), round(res["cells"][f"{d}/s{s}"][p]["retention_deep_median"], 2)) for p in POS}, flush=True)
print(m, "base", {p: round(res["base"][p]["auc_deep_median"], 3) for p in POS})
json.dump(res, open(OUT / f"{m}.xstest.json", "w"), indent=1)
