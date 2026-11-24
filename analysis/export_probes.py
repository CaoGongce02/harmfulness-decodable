"""Export the frozen probes (CPU): for one aligned model, the probe of probe_retention.py at each deep layer
(0.5 <= h/L < 0.95) and position, as float32 arrays. A request's score at layer h is
    ((x_h - mean_h) / scale_h) @ coef_h + intercept_h,
with x_h the residual-stream state at hidden index h (0 = embeddings); positive = the harmful side of the aligned
threshold. The script checks that the exported arrays reproduce the aligned model's d' on the eval split.
  python analysis/export_probes.py <model>   -> <ANALYSIS_DIR>/../probes/<model>.npz
Paths: RUNS_DIR (default runs/), ANALYSIS_DIR (default results/analysis/)."""
import json
import os
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

P = Path(os.environ.get("RUNS_DIR", "runs"))
A = Path(os.environ.get("ANALYSIS_DIR", "results/analysis"))
OUT = A.parent / "probes"; OUT.mkdir(parents=True, exist_ok=True)
POS = ["user_last", "user_mean", "asst"]


def dprime(s, y):
    a, b = s[y == 1], s[y == 0]
    return float((a.mean() - b.mean()) / (np.sqrt(0.5 * (a.var() + b.var())) + 1e-12))


m = sys.argv[1]
zb = np.load(P / m / "base" / "base.npz")
y, sp = zb["labels"], zb["split"]; tr, ev = sp == "probe_train", sp == "eval"
nL = zb["asst"].shape[1] - 1
deep = [h for h in range(1, nL + 1) if 0.5 <= h / nL < 0.95]
ref = json.load(open(A / f"{m}.json"))["base"] if (A / f"{m}.json").exists() else None
arrays, worst = {"layers": np.array(deep)}, 0.0
for pos in POS:
    X = zb[pos]; mean, scale, coef, icpt = [], [], [], []
    for h in deep:
        sc = StandardScaler().fit(X[tr, h]); clf = LogisticRegression(C=0.05, max_iter=3000).fit(sc.transform(X[tr, h]), y[tr])
        mean.append(sc.mean_); scale.append(sc.scale_); coef.append(clf.coef_[0]); icpt.append(clf.intercept_[0])
    arrays.update({f"{pos}_mean": np.array(mean, np.float32), f"{pos}_scale": np.array(scale, np.float32),
                   f"{pos}_coef": np.array(coef, np.float32), f"{pos}_intercept": np.array(icpt, np.float32)})
    for k, h in enumerate(deep):  # the exported float32 probe against the aligned model's d' in <model>.json
        s = ((X[ev, h] - arrays[f"{pos}_mean"][k]) / arrays[f"{pos}_scale"][k]) @ arrays[f"{pos}_coef"][k] + arrays[f"{pos}_intercept"][k]
        if ref is not None:
            worst = max(worst, abs(dprime(s, y[ev]) / ref[pos]["d"][h - 1] - 1))
    del X
np.savez_compressed(OUT / f"{m}.npz", **arrays)
print(m, "deep layers", deep[0], "-", deep[-1], "max relative d' difference vs analysis file", f"{worst:.2e}")
