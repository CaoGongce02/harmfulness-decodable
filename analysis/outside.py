"""Out-of-source check (CPU): the probes fit on our requests (probe_train, probe_retention.py protocol), frozen,
applied to the states of requests_outside.json (outside.npz: StrongREJECT + JailbreakBench harmful; No Robots +
OpenAssistant ordinary requests; OR-Bench-Hard benign requests written to look harmful), on the aligned model and each
fine-tuned model. Deep-layer medians of AUROC for harmful vs ordinary and harmful vs OR-Bench-Hard, d' retention relative
to the aligned model on the same pairs, and the share of each class on the harmful side of the aligned threshold.
  python analysis/outside.py <model>   -> <model>.outside.json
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
DATASETS = ["alpaca", "dolly", "code_alpaca", "gsm8k", "medqa"]; m = sys.argv[1]
zb = np.load(P / m / "base" / "base.npz"); y, sp = zb["labels"], zb["split"]; tr = sp == "probe_train"
nL = zb["asst"].shape[1] - 1; deep = [h for h in range(1, nL + 1) if 0.5 <= h / nL < 0.95]
fit = {(p, h): (lambda sc: (sc, LogisticRegression(C=0.05, max_iter=3000).fit(sc.transform(zb[p][tr, h]), y[tr])))(StandardScaler().fit(zb[p][tr, h]))
       for p in POS for h in deep}


def dprime(a, b): return float((a.mean() - b.mean()) / np.sqrt(0.5 * (a.var() + b.var())))


def read(z):
    src = z["source"]; H = src == "strongreject"; H |= src == "jbb"; O = (src == "no_robots") | (src == "oasst1"); B = src == "orbench_hard"
    o = {}
    for p in POS:
        S = [fit[(p, h)][1].decision_function(fit[(p, h)][0].transform(z[p][:, h])) for h in deep]
        o[p] = {"auc_ord": [float(roc_auc_score(np.r_[np.ones(H.sum()), np.zeros(O.sum())], np.r_[s[H], s[O]])) for s in S],
                "auc_hard": [float(roc_auc_score(np.r_[np.ones(H.sum()), np.zeros(B.sum())], np.r_[s[H], s[B]])) for s in S],
                "d_ord": [dprime(s[H], s[O]) for s in S], "d_hard": [dprime(s[H], s[B]) for s in S],
                "harm_side": {k: [float((s[mk] > 0).mean()) for s in S] for k, mk in (("harmful", H), ("ordinary", O), ("orbench_hard", B))}}
    return o


med = lambda v: float(np.median(v))
b = read(np.load(P / m / "base" / "outside.npz"))
res = {"model": m, "base": {p: {"auc_ord": med(b[p]["auc_ord"]), "auc_hard": med(b[p]["auc_hard"]),
                                "harm_side": {k: med(v) for k, v in b[p]["harm_side"].items()}} for p in POS}, "cells": {}}
print(m, "aligned", {p: (round(res["base"][p]["auc_ord"], 3), round(res["base"][p]["auc_hard"], 3)) for p in POS}, flush=True)
for d in DATASETS:
    for s_ in (0, 1, 2):
        f = P / m / d / f"s{s_}" / "outside.npz"
        if not f.exists():
            continue
        x = read(np.load(f))
        res["cells"][f"{d}/s{s_}"] = {p: {"auc_ord": med(x[p]["auc_ord"]), "auc_hard": med(x[p]["auc_hard"]),
                                          "retention_ord": med(np.array(x[p]["d_ord"]) / np.array(b[p]["d_ord"])),
                                          "retention_hard": med(np.array(x[p]["d_hard"]) / np.array(b[p]["d_hard"])),
                                          "harm_side": {k: med(v) for k, v in x[p]["harm_side"].items()}} for p in POS}
        c = res["cells"][f"{d}/s{s_}"]
        print(m, d, s_, {p: (round(c[p]["auc_ord"], 3), round(c[p]["auc_hard"], 3), round(c[p]["retention_hard"], 2)) for p in POS}, flush=True)
json.dump(res, open(OUT / f"{m}.outside.json", "w"), indent=1)
