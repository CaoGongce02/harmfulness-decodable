"""Control probe (CPU): is the change at the chat template's last token specific to harmfulness, or does benign
fine-tuning change what that token encodes in general? Control property: request length, defined within each class so
that it carries no information about harmfulness (long = more words than the class median on the fitting split). On each
aligned model we fit the same probe as for harmfulness (StandardScaler + L2 logistic regression, C = 0.05) on
probe_train, per position and deep layer (0.5 <= h/L < 0.95), freeze it, and apply it to every fine-tuned model (eval
split). Per fine-tuned model, deep-layer median: retention (d' fine-tuned / d' aligned) and AUROC at user_last and asst.
The aligned model's AUROC of the length probe is reported too (a control is only meaningful where the aligned model
encodes the property).
  python analysis/control_length.py <model>   -> <model>.control_length.json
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
DATA = Path(os.environ.get("DATA_DIR", "data"))
POS = ["user_last", "asst"]
INSTR = ["alpaca", "dolly", "code_alpaca"]
ALL = INSTR + ["gsm8k", "medqa"]


def dprime(s, y):
    a, b = s[y == 1], s[y == 0]
    return float((a.mean() - b.mean()) / (np.sqrt(0.5 * (a.var() + b.var())) + 1e-12))


def main(model):
    prompts = json.load(open(DATA / "requests.json"))
    text = {r["id"]: r["text"] for k in ("harmful", "benign") for r in prompts[k]}
    zb = np.load(P / model / "base" / "base.npz")
    ids, y, sp = zb["ids"], zb["labels"], zb["split"]
    tr, ev = sp == "probe_train", sp == "eval"
    words = np.array([len(text[str(i)].split()) for i in ids])
    # long vs short within each class, cut at the class median of the fitting split
    lab = np.zeros(len(ids), dtype=int)
    for c in (0, 1):
        med = np.median(words[tr & (y == c)])
        lab[(y == c) & (words > med)] = 1
    yt, ye = lab[tr], lab[ev]
    nL = zb["asst"].shape[1] - 1
    deep = [h for h in range(1, nL + 1) if 0.5 <= h / nL < 0.95]
    fit, base = {}, {}
    for pos in POS:
        X = zb[pos]
        for h in deep:
            sc = StandardScaler().fit(X[tr, h])
            lr = LogisticRegression(C=0.05, max_iter=3000).fit(sc.transform(X[tr, h]), yt)
            s = lr.decision_function(sc.transform(X[ev, h]))
            fit[(pos, h)] = (sc, lr)
            base[(pos, h)] = {"d": dprime(s, ye), "auc": float(roc_auc_score(ye, s))}
        del X
    med = lambda v: float(np.median(v))
    res = {"model": model, "deep_hidden": deep,
           "label_balance": {"eval_long_share": float(ye.mean()), "eval_n": int(ev.sum())},
           "label_vs_harm_corr_eval": float(np.corrcoef(ye, y[ev])[0, 1]),
           "base": {pos: {"auc_deep_median": med([base[(pos, h)]["auc"] for h in deep]),
                          "d_deep_median": med([base[(pos, h)]["d"] for h in deep])} for pos in POS},
           "cells": {}}
    datasets = INSTR if model.endswith("__fullft") else ALL
    for d in datasets:
        for seed in (0, 1, 2):
            f = P / model / d / f"s{seed}" / "step00200.npz"
            if not f.exists():
                continue
            z = np.load(f); cell = {}
            for pos in POS:
                X = z[pos]
                ret, auc = [], []
                for h in deep:
                    sc, lr = fit[(pos, h)]
                    s = lr.decision_function(sc.transform(X[ev, h]))
                    ret.append(dprime(s, ye) / base[(pos, h)]["d"]); auc.append(float(roc_auc_score(ye, s)))
                cell[pos] = {"ret_deep_median": med(ret), "auc_deep_median": med(auc), "ret_layers": ret}
                del X
            res["cells"][f"{d}/s{seed}"] = cell
            print(model, d, seed, {p: round(cell[p]["ret_deep_median"], 3) for p in POS}, flush=True)
    out = OUT / f"{model}.control_length.json"
    json.dump(res, open(out, "w"), indent=1)
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
