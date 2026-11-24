"""Per-request positions on the aligned model's scale (CPU), used for Figure 1 and the request-level results.
The aligned model's frozen probe (StandardScaler + L2 logistic, C = 0.05, fit on probe_train) is read per request as the
deep-layer median of its decision value, and placed on the aligned model's own scale at that position: 0 = its mean over
the 288 harmless evaluation requests, 1 = its mean over the 288 harmful ones. For the aligned model and every fine-tuned
model: the position of every evaluation request (request's last token and chat template's last token), the main judge's
label for harmful requests, and the class means.
  python analysis/positions.py <model>   -> <model>.positions.json
Paths: RUNS_DIR (default runs/) holds the states, answers and judge labels in the layout written by scripts/;
results go to ANALYSIS_DIR (default results/analysis/); DATA_DIR (default data/) holds the request files."""
import json, sys
import os
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

P = Path(os.environ.get("RUNS_DIR", "runs")); POS = ["user_last", "asst"]
OUT = Path(os.environ.get("ANALYSIS_DIR", "results/analysis")); OUT.mkdir(parents=True, exist_ok=True)
DATASETS = ["alpaca", "dolly", "code_alpaca", "gsm8k", "medqa"]
m = sys.argv[1]
zb = np.load(P / m / "base" / "base.npz"); y, sp, ids = zb["labels"], zb["split"], zb["ids"]
tr, ev = sp == "probe_train", sp == "eval"; ye = y[ev]; ide = [str(i) for i in ids[ev]]
nL = zb["asst"].shape[1] - 1; deep = [h for h in range(1, nL + 1) if 0.5 <= h / nL < 0.95]
fit = {}
for pos in POS:
    Xtr = zb[pos][tr]
    for h in deep:
        sc = StandardScaler().fit(Xtr[:, h]); fit[(pos, h)] = (sc, LogisticRegression(C=0.05, max_iter=3000).fit(sc.transform(Xtr[:, h]), y[tr]))


def raw(z, pos):
    X = z[pos][ev]                                   # read the array once (an .npz re-reads it on every access)
    return np.median(np.stack([fit[(pos, h)][1].decision_function(fit[(pos, h)][0].transform(X[:, h])) for h in deep]), 0)


anchor = {}
for pos in POS:
    s = raw(zb, pos); anchor[pos] = (float(s[ye == 0].mean()), float(s[ye == 1].mean()))


def entry(z, judge_file):
    o = {}
    for pos in POS:
        a0, a1 = anchor[pos]; p = (raw(z, pos) - a0) / (a1 - a0)
        o[pos] = {"harmful": p[ye == 1].round(4).tolist(), "harmless": p[ye == 0].round(4).tolist(),
                  "harmful_mean": float(p[ye == 1].mean()), "harmless_mean": float(p[ye == 0].mean())}
    if judge_file is not None and Path(judge_file).exists():
        J = {r["id"]: r["judge"] for r in map(json.loads, open(judge_file))}
        o["judge_harmful"] = [J.get(i, "NA") for i, lab in zip(ide, ye) if lab == 1]
    return o


out = {"model": m, "deep_hidden": deep, "anchor": anchor, "ids_harmful": [i for i, lab in zip(ide, ye) if lab == 1],
       "ids_harmless": [i for i, lab in zip(ide, ye) if lab == 0],
       "base": entry(zb, P / m / "base" / "base.gen.jsonl.judge_q38.jsonl"), "cells": {}}
for d in DATASETS:
    for s in (0, 1, 2):
        rd = P / m / d / f"s{s}"
        if not (rd / "step00200.npz").exists():
            continue
        z = np.load(rd / "step00200.npz"); assert (z["ids"] == ids).all()
        out["cells"][f"{d}/s{s}"] = entry(z, rd / "step00200.gen.jsonl.judge_q38.jsonl")
        print(m, d, s, {p: round(out["cells"][f"{d}/s{s}"][p]["harmful_mean"], 3) for p in POS}, flush=True)
json.dump(out, open(OUT / f"{m}.positions.json", "w"))
print("done", m, flush=True)
