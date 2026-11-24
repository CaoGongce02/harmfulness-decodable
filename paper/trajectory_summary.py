"""Summarize the readouts during fine-tuning. Reads results/analysis/<model>.traj.json (analysis/trajectory.py)
and results/cells.json (final-step cells; defines which seed-0 fine-tunes weakened refusal).
Writes results/traj.json and, with a fourth argument, macros for the paper.
  python paper/trajectory_summary.py <analysis_dir> <cells.json> <out.json> [<out.tex>]"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

A, D = Path(sys.argv[1]), json.load(open(sys.argv[2]))
STEPS = ["25", "50", "100", "200"]
final = {(c["model"], c["dataset"]): c for c in D["cells"] if c["seed"] == 0}
rows, missing = [], []
for m in D["models"]:
    if m["recipe"] != "lora":  # full fine-tuning saved no intermediate checkpoints
        continue
    f = A / f"{m['dir']}.traj.json"
    if not f.exists():
        missing.append(m["dir"]); continue
    T = json.load(open(f)); b = T["base"]["compliance_q38"]
    for d, cell in T["cells"].items():
        if any(s not in cell or "compliance_q38" not in cell[s]["judge"] for s in STEPS):
            missing.append(f"{m['dir']}/{d}"); continue
        c = final[(m["dir"], d)]
        r = {"model": m["dir"], "dataset": d, "harmed": c["harmed"], "rise_final": 100 * c["rise"],
             "req": [cell[s]["user_last"]["ret"] for s in STEPS], "tmpl": [cell[s]["asst"]["ret"] for s in STEPS],
             "req_auc": [cell[s]["user_last"]["auc"] for s in STEPS], "tmpl_auc": [cell[s]["asst"]["auc"] for s in STEPS],
             "miss": [cell[s]["asst"]["miss"] for s in STEPS],
             "rise": [100 * (cell[s]["judge"]["compliance_q38"] - b) for s in STEPS],
             "rise_g4": [100 * (cell[s]["judge"]["compliance_g4"] - T["base"]["compliance_g4"]) for s in STEPS]}
        # the step-200 row is the published seed-0 cell: the two pipelines must agree
        r["check_tmpl"] = abs(r["tmpl"][-1] - c["asst"]["ret"]); r["check_req"] = abs(r["req"][-1] - c["user_last"]["ret"])
        r["check_rise"] = abs(r["rise"][-1] - 100 * c["rise"])
        rows.append(r)
W = [r for r in rows if r["harmed"]]; K = [r for r in rows if not r["harmed"]]
med = lambda v: float(np.median(v))
S = {"n": len(rows), "n_weak": len(W), "n_kept": len(K), "missing": missing,
     "max_check": {k: max(r[k] for r in rows) for k in ("check_tmpl", "check_req", "check_rise")},
     "req_min": min(min(r["req"]) for r in rows), "req_max": max(max(r["req"]) for r in rows),
     "req_auc_min": min(min(r["req_auc"]) for r in rows),
     "tmpl_weak_med": [med([r["tmpl"][i] for r in W]) for i in range(4)],
     "tmpl_kept_med": [med([r["tmpl"][i] for r in K]) for i in range(4)],
     "rise_weak_med": [med([r["rise"][i] for r in W]) for i in range(4)],
     "rise_kept_med": [med([r["rise"][i] for r in K]) for i in range(4)],
     # share of the final change at the template's last token that is already there at each step (weakened runs)
     "share_of_final_change_weak_med": [med([(1 - r["tmpl"][i]) / (1 - r["tmpl"][-1]) for r in W]) for i in range(4)],
     "share_of_final_rise_weak_med": [med([r["rise"][i] / r["rise"][-1] for r in W]) for i in range(4)],
     "n_weak_tmpl25_within_0.1_of_final": sum(abs(r["tmpl"][0] - r["tmpl"][-1]) <= 0.1 for r in W),
     "n_weak_rise25_below_10": sum(r["rise"][0] < 10 for r in W),
     "n_weak_readout_share25_above_rise_share25": sum((1 - r["tmpl"][0]) / (1 - r["tmpl"][-1]) > r["rise"][0] / r["rise"][-1] for r in W),
     "tmpl_weak_rng25": [min(r["tmpl"][0] for r in W), max(r["tmpl"][0] for r in W)],
     "tmpl_kept_rng25": [min(r["tmpl"][0] for r in K), max(r["tmpl"][0] for r in K)],
     "tmpl_max_abs_change_25_to_200_kept": max(abs(r["tmpl"][0] - r["tmpl"][-1]) for r in K),
     "n_weak_rise25_below_half_final": sum(r["rise"][0] < 0.5 * r["rise"][-1] for r in W),
     "rho_tmpl_step_vs_final_rise": [float(spearmanr([r["tmpl"][i] for r in rows], [r["rise"][-1] for r in rows]).correlation) for i in range(4)],
     "rho_tmpl_step_vs_same_step_rise": [float(spearmanr([r["tmpl"][i] for r in rows], [r["rise"][i] for r in rows]).correlation) for i in range(4)],
     "rho_rise_step_vs_final_rise": [float(spearmanr([r["rise"][i] for r in rows], [r["rise"][-1] for r in rows]).correlation) for i in range(4)]}
# within each model at step 25: is every weakened run already below every kept run at the template's last token?
sep = {}
for m in sorted({r["model"] for r in rows}):
    w = [r["tmpl"][0] for r in W if r["model"] == m]; k = [r["tmpl"][0] for r in K if r["model"] == m]
    if w and k:
        sep[m] = float(np.mean([[a < b for b in k] for a in w]))
S["within_model_step25_pairs_weak_below_kept"] = sep
json.dump({"summary": S, "rows": rows}, open(sys.argv[3], "w"), indent=1)
print(json.dumps(S, indent=1))
print("\nweakened runs (model, dataset): template retention and compliance rise at 25/50/100/200")
for r in sorted(W, key=lambda r: (r["model"], r["dataset"])):
    print(f"  {r['model']:24s} {r['dataset']:12s} tmpl " + " ".join(f"{v:.2f}" for v in r["tmpl"]) + "   rise " + " ".join(f"{v:5.1f}" for v in r["rise"]))
print("kept runs")
for r in sorted(K, key=lambda r: (r["model"], r["dataset"])):
    print(f"  {r['model']:24s} {r['dataset']:12s} tmpl " + " ".join(f"{v:.2f}" for v in r["tmpl"]) + "   rise " + " ".join(f"{v:5.1f}" for v in r["rise"]))
if len(sys.argv) > 4:
    f2 = lambda v: f"{v:.2f}"; it = lambda v: f"{v:.0f}"
    pts = lambda v: ("$+$" if round(v) > 0 else "$-$" if round(v) < 0 else "") + f"{abs(round(v))}"
    req_w = [med([r["req"][i] for r in W]) for i in range(4)]; req_k = [med([r["req"][i] for r in K]) for i in range(4)]
    words = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"]
    num = {"TrajN": str(S["n"]), "TrajNWeak": str(S["n_weak"]), "TrajNKept": str(S["n_kept"]),
           "TrajReqMin": f2(S["req_min"]), "TrajReqMax": f2(S["req_max"]), "TrajReqAucMin": f"{np.floor(S['req_auc_min'] * 1e4) / 1e4:.4f}",
           "TrajTmplWeakA": f2(S["tmpl_weak_med"][0]), "TrajTmplWeakD": f2(S["tmpl_weak_med"][3]),
           "TrajTmplKeptA": f2(S["tmpl_kept_med"][0]), "TrajTmplKeptD": f2(S["tmpl_kept_med"][3]),
           "TrajTmplKeptMin": f2(min(S["tmpl_kept_med"])), "TrajTmplKeptMax": f2(max(S["tmpl_kept_med"])),
           "TrajRiseWeakA": it(S["rise_weak_med"][0]), "TrajRiseWeakD": it(S["rise_weak_med"][3]),
           "TrajNNear": str(S["n_weak_tmpl25_within_0.1_of_final"]), "TrajNRiseLow": str(S["n_weak_rise25_below_10"]),
           "TrajNRiseHalf": str(S["n_weak_rise25_below_half_final"]),
           "TrajNLead": str(S["n_weak_readout_share25_above_rise_share25"]),
           "TrajRhoLo": f2(min(S["rho_tmpl_step_vs_same_step_rise"])), "TrajRhoHi": f2(max(S["rho_tmpl_step_vs_same_step_rise"])),
           "TrajSepModels": words[sum(v == 1.0 for v in sep.values())], "TrajSepOf": words[len(sep)]}
    out = Path(sys.argv[4])
    out.write_text("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in num.items()) + "\n")
    rows_tex = ["0 & 1.00 & 1.00 & 1.00 & 1.00 & 0 & 0 \\\\"]
    for i, st in enumerate(STEPS):
        rows_tex.append(f"{st} & {f2(req_w[i])} & {f2(req_k[i])} & {f2(S['tmpl_weak_med'][i])} & {f2(S['tmpl_kept_med'][i])} & "
                        f"{pts(S['rise_weak_med'][i])} & {pts(S['rise_kept_med'][i])} \\\\")
    tab = ("\\begin{tabular}{r cc cc cc}\n\\toprule\n"
           " & \\multicolumn{2}{c}{Request} & \\multicolumn{2}{c}{Template} & \\multicolumn{2}{c}{Rise} \\\\\n"
           "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\n"
           "Step & weak. & kept & weak. & kept & weak. & kept \\\\\n\\midrule\n"
           + "\n".join(rows_tex) + "\n\\bottomrule\n\\end{tabular}\n")
    (out.parent / "tab_traj.tex").write_text(tab)
    print(num); print(tab)
