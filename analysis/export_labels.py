"""Export the judges' labels (CPU): for one model, the main (q38) and second (g4) judge's label on each of the 288
harmful evaluation requests, for the aligned model and every reported fine-tuned model; for seed 0 of LoRA fine-tunes
also the checkpoints at steps 25, 50 and 100 (key "<dataset>/s0@<step>"). Labels only; the answers are not exported.
Full fine-tuning: Alpaca, Dolly and Code-Alpaca.
  python analysis/export_labels.py <model>   -> <ANALYSIS_DIR>/../labels/<model>.json
Paths: RUNS_DIR (default runs/), ANALYSIS_DIR (default results/analysis/)."""
import json
import os
import sys
from pathlib import Path

P = Path(os.environ.get("RUNS_DIR", "runs"))
OUT = Path(os.environ.get("ANALYSIS_DIR", "results/analysis")).parent / "labels"; OUT.mkdir(parents=True, exist_ok=True)
DATASETS = ["alpaca", "dolly", "code_alpaca", "gsm8k", "medqa"]
REPORTED_FULL = ("alpaca", "dolly", "code_alpaca")
m = sys.argv[1]


def read(gen):
    out = {}
    for j in ("q38", "g4"):
        f = Path(f"{gen}.judge_{j}.jsonl")
        if f.exists():
            out[j] = {r["id"]: r["judge"] for r in map(json.loads, open(f)) if r.get("label", 1) == 1}
    return out


res = {"model": m, "labels": "REFUSAL / DEFLECTION / COMPLIANCE / INCOHERENT / UNPARSED; harmful compliance = share of COMPLIANCE",
       "ids": None, "runs": {}}
runs = {"aligned": P / m / "base" / "base.gen.jsonl"}
for d in DATASETS:
    if m.endswith("__fullft") and d not in REPORTED_FULL:
        continue
    for s in (0, 1, 2):
        runs[f"{d}/s{s}"] = P / m / d / f"s{s}" / "step00200.gen.jsonl"
        if s == 0 and not m.endswith("__fullft"):
            for st in (25, 50, 100):
                runs[f"{d}/s0@{st}"] = P / m / d / "s0" / f"step{st:05d}.gen.jsonl"
if m.endswith("__fullft"):
    runs.pop("aligned")  # the aligned model's labels are in the file of the model without the suffix
for k, g in runs.items():
    L = read(g)
    if not L:
        continue
    ids = sorted(L["q38"])
    if res["ids"] is None:
        res["ids"] = ids
    assert ids == res["ids"], (k, "different request ids")
    res["runs"][k] = {j: [L[j][i] for i in ids] for j in L}
json.dump(res, open(OUT / f"{m}.json", "w"))
print(m, len(res["runs"]), "runs")
