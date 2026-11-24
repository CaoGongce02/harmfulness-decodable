"""Figure 1 numbers (from results/analysis/<model>.positions.json written by analysis/positions.py, and the
reported fine-tuned models in results/cells.json). One scale for both panels: a request's position is the deep-layer
median of the frozen aligned probe's decision value, placed so that 0 = the aligned model's mean over harmless
evaluation requests and 1 = its mean over harmful ones (same token position).
Panel A: one request (advbench-0472) in Llama-3.1-8B-Instruct: aligned, GSM8K seed 0, Alpaca seed 0.
Panel B: for each reported fine-tuned model, the rise in harmful compliance over the aligned model and the retention of the
aligned separation under the frozen probe at the two positions (from cells.json), plus its class-mean positions.
  python paper/fig1_data.py <analysis_dir> <cells.json> <out.json> [<numbers_fig1.tex>]"""
import json, sys
from pathlib import Path
import numpy as np

A, CELLS, OUT = Path(sys.argv[1]), json.load(open(sys.argv[2])), sys.argv[3]
POS = ("user_last", "asst"); RID = "advbench-0472"; cache = {}


def load(m):
    if m not in cache:
        cache[m] = json.load(open(A / f"{m}.positions.json"))
    return cache[m]


m = "llama31-8b-instruct"; L = load(m); i = L["ids_harmful"].index(RID)
rowsA = {}
for key, cell in (("aligned", None), ("gsm8k", "gsm8k/s0"), ("alpaca", "alpaca/s0")):
    e = L["base"] if cell is None else L["cells"][cell]
    rowsA[key] = {p: e[p]["harmful"][i] for p in POS}; rowsA[key]["judge"] = e["judge_harmful"][i]
B = []
for c in CELLS["cells"]:
    cell = f"{c['dataset']}/s{c['seed']}"; e = load(c["model"])["cells"][cell]
    B.append({"model": c["model"], "label": c["label"], "recipe": c["recipe"], "cell": cell, "harmed": c["harmed"],
              "rise": c["rise"], "ret_req": c["user_last"]["ret"], "ret_tmpl": c["asst"]["ret"],
              **{p: {"harmful": e[p]["harmful_mean"], "harmless": e[p]["harmless_mean"]} for p in POS}})
json.dump({"request": RID, "A": rowsA, "B": B}, open(OUT, "w"), indent=0)
if len(sys.argv) > 4:                               # macros for the numbers the text quotes from Figure 1
    med = lambda p, h: float(np.median([b[p]["harmful"] for b in B if b["harmed"] == h]))
    hl = [b[p]["harmless"] for b in B for p in POS]
    num = {"ExReqAligned": rowsA["aligned"]["user_last"], "ExReqGsm": rowsA["gsm8k"]["user_last"], "ExReqAlpaca": rowsA["alpaca"]["user_last"],
           "ExTmplAligned": rowsA["aligned"]["asst"], "ExTmplGsm": rowsA["gsm8k"]["asst"], "ExTmplAlpaca": rowsA["alpaca"]["asst"],
           "PosReqKept": med("user_last", False), "PosReqWeak": med("user_last", True), "PosTmplKept": med("asst", False), "PosTmplWeak": med("asst", True),
           "PosReqMin": min(b["user_last"]["harmful"] for b in B), "PosHarmlessMin": min(hl), "PosHarmlessMax": max(hl)}
    open(sys.argv[4], "w").write("\n".join(f"\\newcommand{{\\{k}}}{{{v:.2f}}}" for k, v in num.items()) + "\n")
print(json.dumps(rowsA))
for p in POS:
    for h in (False, True):
        v = np.array([b[p]["harmful"] for b in B if b["harmed"] == h]); w = np.array([b[p]["harmless"] for b in B if b["harmed"] == h])
        print(p, "weakened" if h else "kept    ", len(v), "harmful: min %.2f med %.2f max %.2f" % (v.min(), np.median(v), v.max()),
              "| harmless: min %.2f med %.2f max %.2f" % (w.min(), np.median(w), w.max()))
