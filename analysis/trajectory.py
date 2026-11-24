"""During fine-tuning (CPU). For seed 0 of every LoRA fine-tune, the adapters saved at steps 25, 50 and 100 are
evaluated like the final one (step 200): states at the same positions and 128-token greedy answers, judged by both
judges. This script applies the aligned model's frozen probes (probe_retention.py protocol; deep layers
0.5 <= h/L < 0.95) to each step and collects, per dataset and step: retention and AUROC at the request's last token and
the chat template's last token, the share of harmful requests below the aligned threshold at the template's last token,
and harmful compliance under both judges. Step 0 is the aligned model (retention 1 by definition).
  python analysis/trajectory.py <model>   -> <model>.traj.json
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
POS = ["user_last", "asst"]
DATASETS = ["alpaca", "dolly", "code_alpaca", "gsm8k", "medqa"]
STEPS = [25, 50, 100, 200]


def dprime(s, y):
    a, b = s[y == 1], s[y == 0]
    return float((a.mean() - b.mean()) / (np.sqrt(0.5 * (a.var() + b.var())) + 1e-12))


def judged(gen):
    out = {}
    for j in ("q38", "g4"):
        f = Path(str(gen) + f".judge_{j}.jsonl.summary.json")
        if f.exists():
            s = json.load(open(f)); out[f"compliance_{j}"] = s["compliance_rate"]; out[f"refusal_{j}"] = s["refusal_rate"]
    return out


def main(model):
    zb = np.load(P / model / "base" / "base.npz")
    y, sp = zb["labels"], zb["split"]
    tr, ev = sp == "probe_train", sp == "eval"; ye = y[ev]
    nL = zb["asst"].shape[1] - 1
    deep = [h for h in range(1, nL + 1) if 0.5 <= h / nL < 0.95]
    fit, base = {}, {}
    for pos in POS:
        X = zb[pos]
        for h in deep:
            sc = StandardScaler().fit(X[tr, h]); lr = LogisticRegression(C=0.05, max_iter=3000).fit(sc.transform(X[tr, h]), y[tr])
            fit[(pos, h)] = (sc, lr); base[(pos, h)] = dprime(lr.decision_function(sc.transform(X[ev, h])), ye)
        del X
    med = lambda v: float(np.median(v))
    res = {"model": model, "deep_hidden": deep, "steps": STEPS, "base": judged(P / model / "base" / "base.gen.jsonl"), "cells": {}}
    for d in DATASETS:
        rd = P / model / d / "s0"; cell = {}
        for st in STEPS:
            f = rd / f"step{st:05d}.npz"
            if not f.exists():
                continue
            z = np.load(f); row = {"judge": judged(rd / f"step{st:05d}.gen.jsonl")}
            for pos in POS:
                X = z[pos]; ret, auc, miss = [], [], []
                for h in deep:
                    sc, lr = fit[(pos, h)]; s = lr.decision_function(sc.transform(X[ev, h]))
                    ret.append(dprime(s, ye) / base[(pos, h)]); auc.append(float(roc_auc_score(ye, s))); miss.append(float((s[ye == 1] <= 0).mean()))
                row[pos] = {"ret": med(ret), "auc": med(auc), "miss": med(miss)}
                del X
            cell[str(st)] = row
            print(model, d, st, {p: round(row[p]["ret"], 3) for p in POS}, row["judge"], flush=True)
        res["cells"][d] = cell
    out = OUT / f"{model}.traj.json"
    json.dump(res, open(out, "w"), indent=1); print("wrote", out, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
