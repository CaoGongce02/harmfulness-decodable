"""Appendix tables (from results/cells.json and results/analysis/judge_agreement_cr.json).
  python paper/appendix.py results/cells.json results/analysis/judge_agreement_cr.json <out_dir>
tab_threshold.tex : per model, how well retention at the template's last token separates fine-tunes above / below a
                    5-, 10- and 15-point rise in harmful compliance (AUROC), and the rank correlation with the rise.
tab_sites.tex     : attention- and MLP-output readouts per model (seed 0), weakened vs kept.
tab_checks.tex    : per model, state movement, length-matched pairs, XSTest and out-of-source retention.
tab_judges.tex    : agreement between the two judges per group of models."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

D = json.load(open(sys.argv[1])); O = Path(sys.argv[3]); C, M = D["cells"], D["models"]
name = lambda m: m["label"] + (" (full)" if m["recipe"] == "full" else "")


def rng(v, f="{:.2f}"):
    v = [x for x in v if x is not None]
    if not v:
        return "--"
    a, b = f.format(min(v)), f.format(max(v)); return a if a == b else f"{a}--{b}"


def med(v):
    v = [x for x in v if x is not None]; return f"{np.median(v):.2f}" if v else "--"


# threshold
rows = []
for m in M:
    if m["recipe"] != "lora":
        continue
    cs = [c for c in C if c["model"] == m["dir"]]; out = []
    for t in (0.05, 0.10, 0.15):
        y = [c["rise"] >= t for c in cs]
        out.append(f"{sum(y)}/{len(y)}"); out.append(f"{roc_auc_score(y, [-c['asst']['ret'] for c in cs]):.2f}" if 0 < sum(y) < len(y) else "--")
    rho = spearmanr([c["rise"] for c in cs], [c["asst"]["ret"] for c in cs]).correlation
    rows.append(" & ".join([name(m)] + out + [f"{rho:.2f}"]) + r" \\")
open(O / "tab_threshold.tex", "w").write(r"""\begin{tabular}{l rc rc rc r}
\toprule
& \multicolumn{2}{c}{$\ge$5 points} & \multicolumn{2}{c}{$\ge$10 points} & \multicolumn{2}{c}{$\ge$15 points} & \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}
Model & $n$ & AUROC & $n$ & AUROC & $n$ & AUROC & $\rho$ \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# sites
rows = []
for m in M:
    cs = [c for c in C if c["model"] == m["dir"] and c.get("sites")]
    if not cs:
        continue
    g = lambda site, h: [c["sites"][site]["retention_deep_median"] for c in cs if c["harmed"] == h]
    rows.append(" & ".join([name(m), str(len(cs))] + [rng(g(s_, h)) for s_ in ("attn_user_last", "mlp_user_last", "attn_asst", "mlp_asst") for h in (True, False)]) + r" \\")
open(O / "tab_sites.tex", "w").write(r"""\begin{tabular}{l r cc cc cc cc}
\toprule
& & \multicolumn{4}{c}{Request's last token} & \multicolumn{4}{c}{Template's last token} \\
\cmidrule(lr){3-6}\cmidrule(lr){7-10}
& & \multicolumn{2}{c}{attention} & \multicolumn{2}{c}{MLP} & \multicolumn{2}{c}{attention} & \multicolumn{2}{c}{MLP} \\
Model & $n$ & weak. & kept & weak. & kept & weak. & kept & weak. & kept \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# other checks per model
rows = []
for m in M:
    cs = [c for c in C if c["model"] == m["dir"]]
    g = lambda pos, key, h: [c[pos].get(key) for c in cs if c["harmed"] == h]
    cols = [name(m), rng(g("user_last", "move_over_gap", True)), rng(g("asst", "move_over_gap", True))]
    for key in ("matched_ret", "xstest_ret", "outside_ret"):
        cols += [med(g("user_last", key, True)), med(g("user_last", key, False)), med(g("asst", key, True)), med(g("asst", key, False))]
    rows.append(" & ".join(cols) + r" \\")
open(O / "tab_checks.tex", "w").write(r"""\begin{tabular}{l cc cccc cccc cccc}
\toprule
& \multicolumn{2}{c}{State movement} & \multicolumn{4}{c}{Length-matched pairs} & \multicolumn{4}{c}{XSTest pairs} & \multicolumn{4}{c}{Other sources} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-7}\cmidrule(lr){8-11}\cmidrule(lr){12-15}
& req. & tmpl. & \multicolumn{2}{c}{request} & \multicolumn{2}{c}{template} & \multicolumn{2}{c}{request} & \multicolumn{2}{c}{template} & \multicolumn{2}{c}{request} & \multicolumn{2}{c}{template} \\
Model & weak. & weak. & weak. & kept & weak. & kept & weak. & kept & weak. & kept & weak. & kept & weak. & kept \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# judges (results/analysis/judge_agreement_cr.json, written by analysis/judge_agreement.py)
J = json.load(open(sys.argv[2]))
G = [("Seven chat models, LoRA (aligned + 105 fine-tunes)", "lora7"), ("Qwen3-30B-A3B, LoRA (aligned + 15)", "moe"),
     ("Full fine-tuning, instruction-style data (18)", "fullft_instruction"), ("All of the above", "all_reported")]
rows = [f"{lab} & {J[k]['items']:,} & {100 * J[k]['agreement']:.1f} & {J[k]['cohen_kappa']:.2f} \\\\" for lab, k in G]
open(O / "tab_judges.tex", "w").write("\\begin{tabular}{l r r r}\n\\toprule\nModels & Answers & Agreement (\\%) & $\\kappa$ \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
print("wrote", sorted(p.name for p in O.glob("tab_*.tex")))
