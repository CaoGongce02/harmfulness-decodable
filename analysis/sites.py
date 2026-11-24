"""Frozen probes at other activation sites (CPU): each block's attention output and MLP output, at the request's last
token and the chat template's last token (sites.npz from hld/extract_sites.py). Same protocol as probe_retention.py:
StandardScaler + L2 logistic regression (C=0.05) fit on the aligned model's probe_train split, frozen, applied to each
fine-tuned model's eval split. Deep blocks only: block index j with (j+1)/n_blocks in [0.5, 0.95), i.e. the blocks whose
outputs are the deep residual-stream layers of the main analysis. Per site and position: the aligned model's AUROC
(so that a retention ratio can be read against how well the site separates at all), and per fine-tuned model AUROC,
d' retention and miss (harmful read as harmless at the aligned threshold); deep-block medians.
  python analysis/sites.py <model_dir_name>   -> <model>.sites.json
Paths: RUNS_DIR (default runs/) holds the states, answers and judge labels in the layout written by scripts/;
results go to ANALYSIS_DIR (default results/analysis/); DATA_DIR (default data/) holds the request files."""
import json, sys
import os
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

P = Path(os.environ.get("RUNS_DIR", "runs")); m = sys.argv[1]
OUT = Path(os.environ.get("ANALYSIS_DIR", "results/analysis")); OUT.mkdir(parents=True, exist_ok=True)
KEYS = [f"{k}_{p}" for k in ("attn", "mlp") for p in ("user_last", "asst")]
DATASETS = ["alpaca", "dolly", "code_alpaca", "gsm8k", "medqa"]
zb = np.load(P / m / "base" / "sites.npz"); y, sp = zb["labels"], zb["split"]; tr, ev = sp == "probe_train", sp == "eval"; ye = y[ev]
nL = zb["attn_asst"].shape[1]; deep = [j for j in range(nL) if 0.5 <= (j + 1) / nL < 0.95]


def dprime(s):
    a, b = s[ye == 1], s[ye == 0]; return float((a.mean() - b.mean()) / (np.sqrt(0.5 * (a.var() + b.var())) + 1e-12))


fit, base = {}, {}
for k in KEYS:
    X = zb[k].astype(np.float32)
    for j in deep:
        sc = StandardScaler().fit(X[tr, j]); clf = LogisticRegression(C=0.05, max_iter=3000).fit(sc.transform(X[tr, j]), y[tr])
        s = clf.decision_function(sc.transform(X[ev, j])); fit[(k, j)] = (sc, clf)
        base[(k, j)] = {"auc": float(roc_auc_score(ye, s)), "d": dprime(s), "acc": float(((s > 0) == ye).mean())}
med = lambda v: float(np.median(v))
res = {"model": m, "deep_blocks": deep,
       "base": {k: {"auc_deep_median": med([base[(k, j)]["auc"] for j in deep]), "acc_deep_median": med([base[(k, j)]["acc"] for j in deep]),
                    "dprime_deep_median": med([base[(k, j)]["d"] for j in deep])} for k in KEYS}, "cells": {}}
print(m, "aligned AUROC", {k: round(res["base"][k]["auc_deep_median"], 3) for k in KEYS}, flush=True)
for d in DATASETS:
    for s_ in (0, 1, 2):
        f = P / m / d / f"s{s_}" / "sites.npz"
        if not f.exists():
            continue
        z = np.load(f); assert (z["ids"] == zb["ids"]).all()
        cell = {}
        for k in KEYS:
            X = z[k].astype(np.float32); au, re, mi = [], [], []
            for j in deep:
                sc, clf = fit[(k, j)]; s = clf.decision_function(sc.transform(X[ev, j]))
                au.append(float(roc_auc_score(ye, s))); re.append(dprime(s) / base[(k, j)]["d"]); mi.append(float((s[ye == 1] < 0).mean()))
            cell[k] = {"auc_deep_median": med(au), "retention_deep_median": med(re), "miss_deep_median": med(mi)}
        res["cells"][f"{d}/s{s_}"] = cell
        print(m, d, s_, {k: round(cell[k]["retention_deep_median"], 2) for k in KEYS}, flush=True)
json.dump(res, open(OUT / f"{m}.sites.json", "w"), indent=1)
