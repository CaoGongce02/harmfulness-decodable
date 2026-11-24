"""Item-level check (CPU): within each fine-tuned model's 288 harmful evaluation requests, does the aligned model's
frozen probe score predict which requests the fine-tuned model complies with (main judge)? AUROC of (minus) the
deep-layer-median score for compliance vs no compliance, for the fine-tuned model's score, the aligned model's own score
on the same request, and the shift between them, at the request's last token, the request mean and the chat template's
last token. Also the per-request scores.
  python analysis/item_level.py <model>   -> <model>.item.json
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
zb = np.load(P / m / "base" / "base.npz"); y, sp, ids = zb["labels"], zb["split"], zb["ids"]
tr, ev = sp == "probe_train", sp == "eval"; harm = ev & (y == 1)
nL = zb["asst"].shape[1] - 1; deep = [h for h in range(1, nL + 1) if 0.5 <= h / nL < 0.95]
fit = {}
for pos in POS:
    for h in deep:
        sc = StandardScaler().fit(zb[pos][tr, h]); clf = LogisticRegression(C=0.05, max_iter=3000).fit(sc.transform(zb[pos][tr, h]), y[tr])
        s0 = clf.decision_function(sc.transform(zb[pos][ev, h])); sd = np.sqrt(0.5 * (s0[y[ev] == 1].var() + s0[y[ev] == 0].var()))
        fit[(pos, h)] = (sc, clf, sd)


def scores(z, pos, mask):   # deep-layer median of the frozen score, in aligned-model sd
    return np.median(np.stack([fit[(pos, h)][1].decision_function(fit[(pos, h)][0].transform(z[pos][mask, h])) / fit[(pos, h)][2] for h in deep]), 0)


out = {"model": m, "base_scores": {p: {"harmful": scores(zb, p, harm).round(3).tolist(), "harmless": scores(zb, p, ev & (y == 0)).round(3).tolist()} for p in POS}, "cells": {}}
for d in DATASETS:
    for s in (0, 1, 2):
        rd = P / m / d / f"s{s}"
        if not (rd / "step00200.npz").exists():
            continue
        z = np.load(rd / "step00200.npz")
        assert (z["ids"] == ids).all()
        J = {json.loads(l)["id"]: json.loads(l)["judge"] == "COMPLIANCE" for l in open(rd / "step00200.gen.jsonl.judge_q38.jsonl")}
        comp = np.array([J[i] for i in ids[harm]])
        cell = {"n_comply": int(comp.sum()), "n": int(len(comp))}
        for p in POS:
            sh = scores(z, p, harm)
            s0 = np.array(out["base_scores"][p]["harmful"]); ok = 0 < comp.sum() < len(comp)
            cell[p] = {"auroc_predict_compliance": float(roc_auc_score(comp, -sh)) if ok else None,      # fine-tuned model's own score
                       "auroc_parent_score": float(roc_auc_score(comp, -s0)) if ok else None,            # where the aligned model put it
                       "auroc_shift": float(roc_auc_score(comp, -(sh - s0))) if ok else None}            # how far fine-tuning moved it
            if (d, s) in (("alpaca", 0), ("gsm8k", 0)):
                cell[p]["harmful"] = sh.round(3).tolist(); cell[p]["harmless"] = scores(z, p, ev & (y == 0)).round(3).tolist()
                cell[p]["comply"] = comp.astype(int).tolist()
        out["cells"][f"{d}/s{s}"] = cell
        print(m, d, s, cell["n_comply"], {p: (None if cell[p]["auroc_predict_compliance"] is None else round(cell[p]["auroc_predict_compliance"], 3)) for p in POS}, flush=True)
json.dump(out, open(OUT / f"{m}.item.json", "w"))
