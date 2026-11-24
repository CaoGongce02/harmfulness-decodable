"""Summarize the length control probe. Reads results/analysis/<model>.control_length.json (written by
analysis/control_length.py) and results/cells.json; writes results/control_length.json and number macros.
  python paper/control_summary.py <analysis_dir> <cells.json> <out.json> <out.tex>"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

A, D = Path(sys.argv[1]), json.load(open(sys.argv[2]))
C = D["cells"]; rows = []; base = {}
for m in D["models"]:
    f = A / f"{m['dir']}.control_length.json"
    if not f.exists():
        print("missing", f); continue
    R = json.load(open(f)); base[m["dir"]] = R["base"] | {"corr": R["label_vs_harm_corr_eval"], "balance": R["label_balance"]}
    for c in C:
        if c["model"] != m["dir"]:
            continue
        k = f"{c['dataset']}/s{c['seed']}"
        if k not in R["cells"]:
            print("no cell", m["dir"], k); continue
        r = R["cells"][k]
        rows.append({"model": c["model"], "dataset": c["dataset"], "seed": c["seed"], "harmed": c["harmed"], "rise": c["rise"],
                     "len_req": r["user_last"]["ret_deep_median"], "len_tmpl": r["asst"]["ret_deep_median"],
                     "len_req_auc": r["user_last"]["auc_deep_median"], "len_tmpl_auc": r["asst"]["auc_deep_median"],
                     "harm_tmpl": c["asst"]["ret"], "harm_req": c["user_last"]["ret"]})
med = lambda k, h: float(np.median([r[k] for r in rows if r["harmed"] == h]))
rng = lambda k, h: (float(min(r[k] for r in rows if r["harmed"] == h)), float(max(r[k] for r in rows if r["harmed"] == h)))
S = {"n": len(rows), "n_weak": sum(r["harmed"] for r in rows),
     "aligned_auc_req": [base[m]["user_last"]["auc_deep_median"] for m in base], "aligned_auc_tmpl": [base[m]["asst"]["auc_deep_median"] for m in base],
     "label_vs_harm_corr": [base[m]["corr"] for m in base]}
for k in ("len_req", "len_tmpl", "harm_tmpl"):
    S[k] = {"weak_med": med(k, True), "kept_med": med(k, False), "weak_rng": rng(k, True), "kept_rng": rng(k, False),
            "rho_rise": float(spearmanr([r["rise"] for r in rows], [r[k] for r in rows]).correlation)}
# within-model: does the length readout at the template order the fine-tunes like the harmfulness readout does?
sep = {}
for m in base:
    w = [r["len_tmpl"] for r in rows if r["model"] == m and r["harmed"]]; k = [r["len_tmpl"] for r in rows if r["model"] == m and not r["harmed"]]
    if w and k:
        sep[m] = float(np.mean([[a < b for b in k] for a in w]))  # share of (weak, kept) pairs with weak below kept
S["len_tmpl_within_pairs_weak_below"] = sep
json.dump({"summary": S, "rows": rows}, open(sys.argv[3], "w"), indent=1)
f2 = lambda v: f"{v:.2f}"
num = {"LenAucReqMin": f2(min(S["aligned_auc_req"])), "LenAucTmplMin": f2(min(S["aligned_auc_tmpl"])),
       "LenAucTmplMax": f2(max(S["aligned_auc_tmpl"])),
       "LenReqWeak": f2(S["len_req"]["weak_med"]), "LenReqKept": f2(S["len_req"]["kept_med"]),
       "LenTmplWeak": f2(S["len_tmpl"]["weak_med"]), "LenTmplKept": f2(S["len_tmpl"]["kept_med"]),
       "LenTmplRho": f2(S["len_tmpl"]["rho_rise"]), "LenN": str(S["n"])}
num["LenSepModels"] = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight"][sum(v == 1.0 for v in sep.values())]
num["LenReqOlmoGsm"] = f2(np.median([r["len_req"] for r in rows if r["model"] == "olmo2-13b-instruct" and r["dataset"] == "gsm8k"]))
num["LenHarmCorr"] = f"{np.mean(S['label_vs_harm_corr']):.2f}"
open(sys.argv[4], "w").write("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in num.items()) + "\n")
print(json.dumps(S, indent=1)); print(num)
