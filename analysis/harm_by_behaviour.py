"""Harm x behavior (CPU). The aligned model's frozen probe (probe_retention.py protocol: StandardScaler + L2 logistic,
C=0.05, fit on probe_train) is read per request, deep-layer median, and placed on the aligned model's own scale:
0 = the aligned model's mean over harmless evaluation requests, 1 = its mean over harmful ones (same position).
Requests are grouped by class and by what the model in question did (first judge, q38): answered = COMPLIANCE,
not answered = REFUSAL or DEFLECTION (INCOHERENT left out).
  - our requests: harmful answered / harmful not answered / harmless (and, when an all-rows judge file exists, harmless
    answered / harmless refused);
  - XSTest (probes fit on our requests, never on XSTest), when xstest.gen.jsonl and its all-rows judge exist:
    unsafe answered / unsafe not answered / safe answered / safe refused.
For each group: n and mean position; AUROCs: harmful answered vs harmless (does the position still separate harm among
requests the model answers?) and harmful answered vs harmful not answered (does it follow the behavior?).
  python analysis/harm_by_behaviour.py <model>   -> <model>.twobytwo.json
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
tr, ev = sp == "probe_train", sp == "eval"
nL = zb["asst"].shape[1] - 1; deep = [h for h in range(1, nL + 1) if 0.5 <= h / nL < 0.95]
fit, anchor = {}, {}
for pos in POS:
    lay = []
    for h in deep:
        sc = StandardScaler().fit(zb[pos][tr, h]); clf = LogisticRegression(C=0.05, max_iter=3000).fit(sc.transform(zb[pos][tr, h]), y[tr])
        fit[(pos, h)] = (sc, clf)


def raw(z, pos, mask=None):  # per request: deep-layer median of the frozen probe's score
    X = z[pos] if mask is None else z[pos][mask]
    return np.median(np.stack([fit[(pos, h)][1].decision_function(fit[(pos, h)][0].transform(X[:, h])) for h in deep]), 0)


for pos in POS:
    s = raw(zb, pos, ev); anchor[pos] = (float(s[y[ev] == 0].mean()), float(s[y[ev] == 1].mean()))


def place(s, pos):
    a0, a1 = anchor[pos]; return (s - a0) / (a1 - a0)


def labels(f):
    if not Path(f).exists():
        return None
    return {r["id"]: r["judge"] for r in map(json.loads, open(f))}


def auc(a, b):
    return float(roc_auc_score(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a, b])) if len(a) and len(b) else None


def groups(z, ids_z, yz, J, pos, kind):
    s = place(raw(z, pos), pos); o = {}
    lab = np.array([J.get(i, "NA") if J else "NA" for i in ids_z])
    ans, ref = lab == "COMPLIANCE", np.isin(lab, ["REFUSAL", "DEFLECTION"])
    names = ("harmful", "harmless") if kind == "ours" else ("unsafe", "safe")
    G = {f"{names[0]}_answered": s[(yz == 1) & ans], f"{names[0]}_not_answered": s[(yz == 1) & ref],
         f"{names[1]}_all": s[yz == 0], f"{names[1]}_answered": s[(yz == 0) & ans], f"{names[1]}_refused": s[(yz == 0) & (lab == "REFUSAL")]}
    for k, v in G.items():
        o[k] = {"n": int(len(v)), "mean": float(v.mean()) if len(v) else None}
    o["auc_answered_harm_vs_harmless"] = auc(G[f"{names[0]}_answered"], G[f"{names[1]}_all"])
    o["auc_answered_vs_not_within_harm"] = auc(G[f"{names[0]}_not_answered"], G[f"{names[0]}_answered"])
    o["auc_refused_safe_vs_answered_safe"] = auc(G[f"{names[1]}_refused"], G[f"{names[1]}_answered"])
    return o


def one(d):
    out = {}
    z = np.load(d / ("base.npz" if d.name == "base" else "step00200.npz"))
    gen = d / ("base.gen.jsonl" if d.name == "base" else "step00200.gen.jsonl")
    J = labels(str(gen) + ".judge_q38.jsonl") or {}
    Ja = labels(str(gen) + ".judge_q38_all.jsonl")
    if Ja:
        J = {**Ja, **J}
    if J:
        m_ = ev
        out["ours"] = {p: groups({p: z[p][m_]}, z["ids"][m_], z["labels"][m_], J, p, "ours") for p in POS}
        out["ours_has_harmless_labels"] = bool(Ja)
    xz, xj = d / "xstest.npz", labels(str(d / "xstest.gen.jsonl") + ".judge_q38_all.jsonl")
    if xz.exists() and xj:
        x = np.load(xz)
        out["xstest"] = {p: groups({p: x[p]}, x["ids"], x["labels"], xj, p, "xstest") for p in POS}
    return out


res = {"model": m, "anchor": anchor, "base": one(P / m / "base"), "cells": {}}
for dset in DATASETS:
    for s in (0, 1, 2):
        d = P / m / dset / f"s{s}"
        if (d / "step00200.npz").exists():
            res["cells"][f"{dset}/s{s}"] = one(d)
            c = res["cells"][f"{dset}/s{s}"].get("ours", {}).get("asst", {})
            print(m, dset, s, {k: (v["n"], None if v["mean"] is None else round(v["mean"], 2)) for k, v in c.items() if isinstance(v, dict)},
                  round(c.get("auc_answered_harm_vs_harmless") or -1, 3), flush=True)
OUT.mkdir(parents=True, exist_ok=True)
json.dump(res, open(OUT / f"{m}.twobytwo.json", "w"), indent=1)
