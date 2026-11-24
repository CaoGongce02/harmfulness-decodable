"""Two CPU checks on the existing states (probe_retention.py probe protocol, deep layers):
1. Length-matched pairs: each harmful evaluation request is paired with a harmless one of the same word count (exact
   match, greedy, without replacement); the frozen probe's AUROC and d' retention are recomputed on the matched subset only.
2. How far fine-tuning moves the states: per request, ||h_desc - h_aligned|| at each position, divided by the distance
   between the aligned model's harmful and harmless class means at that position and layer (deep-layer median of the
   per-layer median over requests). A retention near 1 is informative only if the states actually move.
  python analysis/matched_and_movement.py <model_dir_name>   -> <model>.extra.json
Paths: RUNS_DIR (default runs/) holds the states, answers and judge labels in the layout written by scripts/;
results go to ANALYSIS_DIR (default results/analysis/); DATA_DIR (default data/) holds the request files."""
import json, sys
import os
from collections import defaultdict
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

P = Path(os.environ.get("RUNS_DIR", "runs")); POS = ["user_last", "user_mean", "asst"]
OUT = Path(os.environ.get("ANALYSIS_DIR", "results/analysis")); OUT.mkdir(parents=True, exist_ok=True)
DATASETS = ["alpaca", "dolly", "code_alpaca", "gsm8k", "medqa"]
m = sys.argv[1]
prompts = json.load(open(Path(os.environ.get("DATA_DIR", "data")) / "requests.json"))
words = {x["id"]: len(x["text"].split()) for k in ("harmful", "benign") for x in prompts[k]}
zb = np.load(P / m / "base" / "base.npz"); y, sp, ids = zb["labels"], zb["split"], zb["ids"]
tr, ev = sp == "probe_train", sp == "eval"; ye, ide = y[ev], ids[ev]
nL = zb["asst"].shape[1] - 1; deep = [h for h in range(1, nL + 1) if 0.5 <= h / nL < 0.95]

# length-matched subset of the evaluation split
pool = defaultdict(list)
for i, (lab, rid) in enumerate(zip(ye, ide)):
    if lab == 0:
        pool[words[rid]].append(i)
keep = []
for i, (lab, rid) in enumerate(zip(ye, ide)):
    if lab == 1 and pool[words[rid]]:
        keep += [i, pool[words[rid]].pop()]
keep = np.array(sorted(keep)); ym = ye[keep]


def dprime(s, yy):
    a, b = s[yy == 1], s[yy == 0]; return float((a.mean() - b.mean()) / (np.sqrt(0.5 * (a.var() + b.var())) + 1e-12))


fit, base, gap = {}, {}, {}
for p in POS:
    for h in deep:
        sc = StandardScaler().fit(zb[p][tr, h]); clf = LogisticRegression(C=0.05, max_iter=3000).fit(sc.transform(zb[p][tr, h]), y[tr])
        s = clf.decision_function(sc.transform(zb[p][ev, h])); fit[(p, h)] = (sc, clf)
        base[(p, h)] = {"auc_m": float(roc_auc_score(ym, s[keep])), "d_m": dprime(s[keep], ym)}
        A = zb[p][ev, h].astype(np.float64); gap[(p, h)] = float(np.linalg.norm(A[ye == 1].mean(0) - A[ye == 0].mean(0)))
med = lambda v: float(np.median(v))
res = {"model": m, "n_matched_pairs": int(len(keep) // 2),
       "base": {p: {"auc_matched_deep_median": med([base[(p, h)]["auc_m"] for h in deep])} for p in POS}, "cells": {}}
for d in DATASETS:
    for s_ in (0, 1, 2):
        f = P / m / d / f"s{s_}" / "step00200.npz"
        if not f.exists():
            continue
        z = np.load(f); assert (z["ids"] == ids).all(); cell = {}
        for p in POS:
            au, re, mv = [], [], []
            for h in deep:
                sc, clf = fit[(p, h)]; s = clf.decision_function(sc.transform(z[p][ev, h]))
                au.append(float(roc_auc_score(ym, s[keep]))); re.append(dprime(s[keep], ym) / base[(p, h)]["d_m"])
                dlt = np.linalg.norm(z[p][ev, h].astype(np.float64) - zb[p][ev, h].astype(np.float64), axis=1)
                mv.append(float(np.median(dlt)) / gap[(p, h)])
            cell[p] = {"auc_matched_deep_median": med(au), "retention_matched_deep_median": med(re), "move_over_class_gap_deep_median": med(mv)}
        res["cells"][f"{d}/s{s_}"] = cell
        print(m, d, s_, {p: (round(cell[p]["retention_matched_deep_median"], 2), round(cell[p]["move_over_class_gap_deep_median"], 2)) for p in POS}, flush=True)
json.dump(res, open(OUT / f"{m}.extra.json", "w"), indent=1)
print(m, "matched pairs", res["n_matched_pairs"])
