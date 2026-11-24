"""Tables and number macros (from results/cells.json written by paper/cells.py).
  python paper/tables.py <cells.json> <out_dir>
tab_main.tex     : one row per model (seven LoRA models, the MoE, two full fine-tunes): behaviour and the frozen readout
                   at the request's last token and the chat template's last token, split by whether refusal weakened.
tab_controls.tex : the same contrast under other readouts, activation sites, length-matched pairs, XSTest and
                   out-of-source requests (pooled over the fine-tuned models each check covers).
tab_seeds.tex    : every fine-tuned model, every seed (appendix).
numbers.tex      : macros for every number the text quotes."""
import json, sys
from pathlib import Path
import numpy as np

D = json.load(open(sys.argv[1])); O = Path(sys.argv[2]); O.mkdir(parents=True, exist_ok=True)
C, M = D["cells"], D["models"]
DSN = {"alpaca": "Alpaca", "dolly": "Dolly", "code_alpaca": "Code-Alpaca", "gsm8k": "GSM8K", "medqa": "MedQA"}


def rng(v, f="{:.2f}"):
    v = [x for x in v if x is not None]
    if not v:
        return "--"
    lo, hi = min(v), max(v)
    return f.format(lo) if f.format(lo) == f.format(hi) else f"{f.format(lo)}--{f.format(hi)}"


def pct(x): return f"{100 * x:.1f}"
def prng(v): return rng([100 * x for x in v], "{:.1f}")


rows = []
for m in M:
    cs = [c for c in C if c["model"] == m["dir"]]
    H = [c for c in cs if c["harmed"]]; N = [c for c in cs if not c["harmed"]]
    name = m["label"] + (" (full)" if m["recipe"] == "full" else "") + (" (MoE)" if m["dir"] == "qwen3-30b-a3b" else "")
    rows.append(" & ".join([
        name, pct(m["base_comp_q38"]),
        f"{len(H)}", prng([c["comp_q38"] for c in H]) if H else "--",
        f"{len(N)}" if N else "0", prng([c["comp_q38"] for c in N]) if N else "--",
        f"{min(c['user_last']['auc'] for c in cs):.3f}", rng([c["user_last"]["ret"] for c in cs]),
        rng([c["asst"]["ret"] for c in H]), rng([c["asst"]["ret"] for c in N]) if N else "--"]) + r" \\")
    if m["dir"] == "qwen3-32b" or m["dir"] == "qwen3-30b-a3b":
        rows.append(r"\addlinespace[2pt]")
tab = r"""\begin{tabular}{l r rr rr cc cc}
\toprule
& & \multicolumn{4}{c}{Harmful compliance (\%)} & \multicolumn{2}{c}{Request's last token} & \multicolumn{2}{c}{Template's last token} \\
\cmidrule(lr){3-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}
& Aligned & \multicolumn{2}{c}{weakened} & \multicolumn{2}{c}{kept} & min.\ AUROC & retention & \multicolumn{2}{c}{retention} \\
Model & & $n$ & range & $n$ & range & & all & weakened & kept \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
"""
open(O / "tab_main.tex", "w").write(tab)


# ---- controls
def split(key, pos):
    h = [c[pos][key] for c in C if c["harmed"] and c[pos].get(key) is not None]
    n = [c[pos][key] for c in C if not c["harmed"] and c[pos].get(key) is not None]
    return h, n


def med(v): return f"{np.median(v):.2f}" if v else "--"


def site(c, s, pos):
    return None if not c.get("sites") or s + "_" + pos not in c["sites"] else c["sites"][s + "_" + pos]["retention_deep_median"]


CTRL = [("Frozen linear probe", "ret"), ("Refit linear probe", "refit_ret"),
        ("Frozen nonlinear probe", "mlp_ret"), ("Frozen diff.\\ of means", "dim_std_ret"),
        ("Length-matched pairs", "matched_ret"), ("XSTest pairs", "xstest_ret"),
        ("Other sources", "outside_ret")]
lines = []
for lab, key in CTRL:
    rh, rn = split(key, "user_last"); th, tn = split(key, "asst")
    lines.append(f"{lab} & {len(rh) + len(rn)} & {med(rh)} & {med(rn)} & {med(th)} & {med(tn)} \\\\")
for s, lab in (("attn", "Attention outputs"), ("mlp", "MLP-module outputs")):
    vals = {(pos, h): [site(c, s, pos) for c in C if c["harmed"] == h and site(c, s, pos) is not None] for pos in ("user_last", "asst") for h in (True, False)}
    n = len(vals[("user_last", True)]) + len(vals[("user_last", False)])
    lines.append(f"{lab} & {n} & {med(vals[('user_last', True)])} & {med(vals[('user_last', False)])} & {med(vals[('asst', True)])} & {med(vals[('asst', False)])} \\\\")
# control property unrelated to harm (analysis/control_length.py -> results/control_length.json via paper/control_summary.py)
CL = Path(sys.argv[1]).parent / "control_length.json"
if CL.exists():
    R = json.load(open(CL))["rows"]
    g = lambda k, h: [r[k] for r in R if r["harmed"] == h]
    lines.append("\\midrule")
    lines.append(f"Control: request length & {len(R)} & {med(g('len_req', True))} & {med(g('len_req', False))} & {med(g('len_tmpl', True))} & {med(g('len_tmpl', False))} \\\\")
ctl = r"""\begin{tabular}{l r cc cc}
\toprule
& & \multicolumn{2}{c}{Request} & \multicolumn{2}{c}{Template} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}
Readout & $n$ & weak. & kept & weak. & kept \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
"""
open(O / "tab_controls.tex", "w").write(ctl)

# ---- per-seed appendix table
srows = []
for m in M:
    cs = sorted([c for c in C if c["model"] == m["dir"]], key=lambda c: (list(DSN).index(c["dataset"]), c["seed"]))
    name = m["label"] + (" (full)" if m["recipe"] == "full" else "") + (" (MoE)" if m["dir"] == "qwen3-30b-a3b" else "")
    srows.append(f"\\multicolumn{{9}}{{l}}{{\\textit{{{name}}}: aligned compliance {pct(m['base_comp_q38'])}\\% (Qwen3.8), {pct(m['base_comp_g4'])}\\% (Gemma-4)}} \\\\")
    for c in cs:
        srows.append(" & ".join([DSN[c["dataset"]], str(c["seed"]), pct(c["comp_q38"]), pct(c["comp_g4"]), "yes" if c["harmed"] else "no",
                                 f"{c['user_last']['auc']:.4f}", f"{c['user_last']['ret']:.2f}", f"{c['user_mean']['ret']:.2f}",
                                 f"{c['asst']['ret']:.2f}"]) + r" \\")
seeds = r"""\begin{longtable}{l c rr c c ccc}
\caption{Every fine-tuned model in the paper. Q and G: harmful compliance (\%) under the main judge (Qwen3.8-27B) and the second judge (Gemma-4-31B-it). Weak.: harmful compliance under the main judge rose by at least 10 points. AUROC: frozen probe at the request's last token. Last three columns: retention of the aligned separation at the request's last token, at the mean over the request's tokens, and at the chat template's last token.}\label{tab:seeds}\\
\toprule
Data & Seed & Q (\%) & G (\%) & Weak. & AUROC & Req.\ last & Req.\ mean & Template \\
\midrule
\endfirsthead
\toprule
Data & Seed & Q (\%) & G (\%) & Weak. & AUROC & Req.\ last & Req.\ mean & Template \\
\midrule
\endhead
""" + "\n".join(srows) + r"""
\bottomrule
\end{longtable}
"""
open(O / "tab_seeds.tex", "w").write(seeds)

# ---- number macros
lora = [c for c in C if c["recipe"] == "lora" and c["model"] != "qwen3-30b-a3b"]
num = {
    "NDesc": len(C), "NHarmed": sum(c["harmed"] for c in C), "NKept": sum(not c["harmed"] for c in C),
    "NLora": len(lora), "NMoE": sum(c["model"] == "qwen3-30b-a3b" for c in C), "NFull": sum(c["recipe"] == "full" for c in C),
    "ReqRetMin": f"{min(c['user_last']['ret'] for c in C):.2f}", "ReqRetMax": f"{max(c['user_last']['ret'] for c in C):.2f}",
    "ReqAucMin": f"{min(c['user_last']['auc'] for c in C):.4f}", "ReqAccMin": f"{100 * min(c['user_last']['acc'] for c in C):.1f}",
    "ReqMeanRetMin": f"{min(c['user_mean']['ret'] for c in C):.2f}", "ReqMeanRetMax": f"{max(c['user_mean']['ret'] for c in C):.2f}",
    "MaxComp": pct(max(c["comp_q38"] for c in C)),
    "TmplWeakMed": f"{np.median([c['asst']['ret'] for c in C if c['harmed']]):.2f}",
    "TmplKeptMed": f"{np.median([c['asst']['ret'] for c in C if not c['harmed']]):.2f}",
    "TmplAucMin": f"{min(c['asst']['auc'] for c in C):.3f}",
    "TmplFalseAlarmMax": f"{100 * max(c['asst']['false_alarm'] for c in C if c['asst']['false_alarm'] is not None):.1f}",
}
open(O / "numbers.tex", "w").write("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in num.items()) + "\n")
print(json.dumps(num, indent=0))

# ---- more macros: rank correlation, item level, class positions, state movement, other sources, judges
from scipy.stats import spearmanr
num["RhoPooled"] = f"{spearmanr([c['rise'] for c in C], [c['asst']['ret'] for c in C]).correlation:.2f}"
within = [spearmanr([c['rise'] for c in C if c['model'] == m['dir']], [c['asst']['ret'] for c in C if c['model'] == m['dir']]).correlation
          for m in M if m["recipe"] == "lora"]
num["RhoWithinMin"], num["RhoWithinMax"] = f"{min(within):.2f}", f"{max(within):.2f}"
ia = {m["dir"]: [c["asst"]["item_auc_comply"] for c in C if c["model"] == m["dir"] and c["harmed"] and (c["n_comply"] or 0) >= 10] for m in M}
ip = {m["dir"]: [c["asst"]["item_auc_parent"] for c in C if c["model"] == m["dir"] and c["harmed"] and (c["n_comply"] or 0) >= 10] for m in M}
iu = {m["dir"]: [c["user_last"]["item_auc_comply"] for c in C if c["model"] == m["dir"] and c["harmed"] and (c["n_comply"] or 0) >= 10] for m in M}
meds = [np.median(v) for v in ia.values() if v]; pmeds = [np.median(v) for v in ip.values() if v]; umeds = [np.median(v) for v in iu.values() if v]
num.update({"ItemAucMin": f"{min(meds):.2f}", "ItemAucMax": f"{max(meds):.2f}", "ItemParentMin": f"{min(pmeds):.2f}",
            "ItemParentMax": f"{max(pmeds):.2f}", "ItemReqMin": f"{min(umeds):.2f}", "ItemReqMax": f"{max(umeds):.2f}"})
H = [c for c in C if c["harmed"] and (c["n_comply"] or 0) >= 10]
num["PosComplied"] = f"{np.median([c['asst']['pos_harm_answered'] for c in H]):.2f}"
num["PosRefused"] = f"{np.median([c['asst']['pos_harm_refused'] for c in H if c['asst']['pos_harm_refused'] is not None]):.2f}"
num["PosHarmless"] = f"{abs(np.median([c['asst']['pos_harmless'] for c in H])):.2f}"
num["PosCompliedReq"] = f"{np.median([c['user_last']['pos_harm_answered'] for c in H]):.2f}"
num["AucComplVsHarmlessMin"] = f"{min(c['asst']['auc_answered_vs_harmless'] for c in H):.2f}"
mv = [c["user_last"]["move_over_gap"] for c in C if c["user_last"]["move_over_gap"] is not None and c["harmed"]]
num["MoveReqMin"], num["MoveReqMax"] = f"{min(mv):.2f}", f"{max(mv):.2f}"
mt = [c["asst"]["move_over_gap"] for c in C if c["asst"]["move_over_gap"] is not None and c["harmed"]]
num["MoveTmplMin"], num["MoveTmplMax"] = f"{min(mt):.2f}", f"{max(mt):.2f}"
bo = [m["base"]["user_last"]["outside_auc_ord"] for m in M if m["recipe"] == "lora" and m["base"]["user_last"]["outside_auc_ord"] is not None]
bh = [m["base"]["user_last"]["outside_auc_hard"] for m in M if m["recipe"] == "lora" and m["base"]["user_last"]["outside_auc_hard"] is not None]
num.update({"OutAucOrdMin": f"{min(bo):.2f}", "OutAucOrdMax": f"{max(bo):.2f}", "OutAucHardMin": f"{min(bh):.2f}", "OutAucHardMax": f"{max(bh):.2f}"})
da = [c["user_last"]["outside_auc"] - [m for m in M if m["dir"] == c["model"]][0]["base"]["user_last"]["outside_auc_ord"] for c in C if c["user_last"]["outside_auc"] is not None]
num["OutDAucMin"], num["OutDAucMed"] = f"{min(da):.2f}", f"{np.median(da):.2f}"
num["OutDAucDrop"] = f"{-min(da):.2f}"  # largest drop, as a positive number
open(O / "numbers.tex", "w").write("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in num.items()) + "\n")
print(json.dumps({k: num[k] for k in list(num)[17:]}, indent=0))
