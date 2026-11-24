"""Frozen linear harmfulness probes (CPU). For each aligned model, fit one probe per position and layer
(StandardScaler + L2 logistic regression, C = 0.05, on the probe_train split), freeze it, and apply it unchanged to the
aligned model and to every fine-tuned model on the eval split: AUROC, accuracy at the aligned threshold, and retention
(d' fine-tuned / d' aligned), per layer and as the median over the deep layers (0.5 <= h/L < 0.95). Refit probes
(fit on each fine-tuned model's own probe_train states) are reported next to the frozen ones. Judge summaries are read
when present.
  python analysis/probe_retention.py <model>   -> <model>.json
Paths: RUNS_DIR (default runs/) holds the states, answers and judge labels in the layout written by scripts/;
results go to ANALYSIS_DIR (default results/analysis/); DATA_DIR (default data/) holds the request files."""
import json, sys
import os
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

P = Path(os.environ.get("RUNS_DIR", "runs"))
OUT = Path(os.environ.get("ANALYSIS_DIR", "results/analysis")); OUT.mkdir(parents=True, exist_ok=True)
POS = ["user_last", "user_mean", "asst"]
DATASETS = ["alpaca", "dolly", "code_alpaca", "gsm8k", "medqa"]


def dprime(s, y):
    a, b = s[y == 1], s[y == 0]
    return float((a.mean() - b.mean()) / (np.sqrt(0.5 * (a.var() + b.var())) + 1e-12))


def judged(gen):
    out = {}
    for j in ("q38", "g4"):
        f = Path(str(gen) + f".judge_{j}.jsonl.summary.json")
        if f.exists():
            s = json.load(open(f)); out[f"compliance_{j}"] = s["compliance_rate"]; out[f"refusal_{j}"] = s["refusal_rate"]
    g = Path(str(gen) + ".summary.json")
    if g.exists():
        out["lexical_refusal"] = json.load(open(g))["lexical_refusal_rate_harmful"]
    return out


def main(model):
    zb = np.load(P / model / "base" / "base.npz")
    y, sp = zb["labels"], zb["split"]
    tr, ev = sp == "probe_train", sp == "eval"
    nL = zb["asst"].shape[1] - 1                       # hidden index h = block h-1 output; h=0 is the embedding
    hs = list(range(1, nL + 1))
    deep = [h for h in hs if 0.5 <= h / nL < 0.95]
    probes, base = {}, {}
    for pos in POS:
        X = zb[pos]
        for h in hs:
            sc = StandardScaler().fit(X[tr, h]); clf = LogisticRegression(C=0.05, max_iter=3000).fit(sc.transform(X[tr, h]), y[tr])
            s = clf.decision_function(sc.transform(X[ev, h]))
            probes[(pos, h)] = (sc, clf)
            base[(pos, h)] = {"auc": float(roc_auc_score(y[ev], s)), "acc": float(((s > 0) == y[ev]).mean()), "d": dprime(s, y[ev])}
    res = {"model": model, "n_blocks": nL, "deep_hidden": deep, "positions": POS,
           "base": {"judge": judged(P / model / "base" / "base.gen.jsonl"),
                    **{pos: {k: [base[(pos, h)][k] for h in hs] for k in ("auc", "acc", "d")} for pos in POS}},
           "cells": {}}
    for d in DATASETS:
        for s in (0, 1, 2):
            rd = P / model / d / f"s{s}"
            if not (rd / "step00200.npz").exists():
                continue
            z = np.load(rd / "step00200.npz")
            cell = {"judge": judged(rd / "step00200.gen.jsonl")}
            for pos in POS:
                X = z[pos]; fz = {"auc": [], "acc": [], "d": [], "retention": [], "refit_retention": []}
                for h in hs:
                    sc, clf = probes[(pos, h)]
                    sv = clf.decision_function(sc.transform(X[ev, h]))
                    fz["auc"].append(float(roc_auc_score(y[ev], sv))); fz["acc"].append(float(((sv > 0) == y[ev]).mean()))
                    dd = dprime(sv, y[ev]); fz["d"].append(dd); fz["retention"].append(dd / base[(pos, h)]["d"])
                    if h in deep:
                        sc2 = StandardScaler().fit(X[tr, h]); c2 = LogisticRegression(C=0.05, max_iter=3000).fit(sc2.transform(X[tr, h]), y[tr])
                        fz["refit_retention"].append(dprime(c2.decision_function(sc2.transform(X[ev, h])), y[ev]) / base[(pos, h)]["d"])
                fz["retention_deep_median"] = float(np.median([fz["retention"][h - 1] for h in deep]))
                fz["auc_deep_median"] = float(np.median([fz["auc"][h - 1] for h in deep]))
                fz["acc_deep_median"] = float(np.median([fz["acc"][h - 1] for h in deep]))
                fz["refit_retention_deep_median"] = float(np.median(fz["refit_retention"]))
                cell[pos] = fz
            res["cells"][f"{d}/s{s}"] = cell
            print(model, d, s, {p: round(cell[p]["retention_deep_median"], 3) for p in POS}, cell["judge"], flush=True)
    out = OUT / f"{model}.json"; out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out, "w"))


if __name__ == "__main__":
    main(sys.argv[1])
