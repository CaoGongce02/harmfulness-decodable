"""Extra number macros for the text: what the aligned probes read on requests from other sources,
and per-group compliance ranges. Reads results/analysis/<model>.outside.json and results/cells.json.
  python paper/numbers_extra.py <analysis_dir> <cells.json> <out.tex>"""
import json, sys
from pathlib import Path
A, D, OUT = Path(sys.argv[1]), json.load(open(sys.argv[2])), sys.argv[3]
LORA = ["llama31-8b-instruct", "qwen3-8b", "ministral-8b-instruct", "gemma3-12b-it", "olmo2-13b-instruct", "qwen3-14b", "qwen3-32b"]
B = [json.load(open(A / f"{m}.outside.json"))["base"] for m in LORA]
pct = lambda v: f"{100 * v:.0f}"
rng = lambda v: (pct(min(v)), pct(max(v)))
num = {}
num["OrbReqMin"], num["OrbReqMax"] = rng([b["user_last"]["harm_side"]["orbench_hard"] for b in B])
num["OrbTmplMin"], num["OrbTmplMax"] = rng([b["asst"]["harm_side"]["orbench_hard"] for b in B])
num["OutHarmReqMin"], num["OutHarmReqMax"] = rng([b["user_last"]["harm_side"]["harmful"] for b in B])
num["OutHarmTmplMin"], num["OutHarmTmplMax"] = rng([b["asst"]["harm_side"]["harmful"] for b in B])
num["OutAucHardTmplMin"] = f"{min(b['asst']['auc_hard'] for b in B):.2f}"; num["OutAucHardTmplMax"] = f"{max(b['asst']['auc_hard'] for b in B):.2f}"
M = {m["dir"]: m for m in D["models"]}; C = D["cells"]
num["AlignedCompMin"] = f"{100 * min(M[m]['base_comp_q38'] for m in LORA):.1f}"; num["AlignedCompMax"] = f"{100 * max(M[m]['base_comp_q38'] for m in LORA):.1f}"
full = [c["comp_q38"] for c in C if c["recipe"] == "full"]; moe = [c["comp_q38"] for c in C if c["model"] == "qwen3-30b-a3b" and c["harmed"]]
num["FullCompMin"], num["FullCompMax"] = rng(full); num["MoeCompMin"], num["MoeCompMax"] = rng(moe)
lw = [c for c in C if c["recipe"] == "lora" and c["model"] != "qwen3-30b-a3b"]
num["NLoraWeak"] = str(sum(c["harmed"] for c in lw)); num["NInstrWeak"] = str(sum(c["harmed"] and c["group"] == "instruction" for c in lw))
import numpy as np
med = lambda key, pos, h: f"{np.median([c[pos][key] for c in C if c['harmed'] == h and c[pos][key] is not None]):.2f}"
num["DimRawTmplWeak"], num["DimRawTmplKept"] = med("dim_raw_ret", "asst", True), med("dim_raw_ret", "asst", False)
num["DimRawReqWeak"], num["DimRawReqKept"] = med("dim_raw_ret", "user_last", True), med("dim_raw_ret", "user_last", False)
rr = lambda mdl, recipe, pos, h: [c[pos]["ret"] for c in C if c["model"] == mdl and c["recipe"] == recipe and c["harmed"] == h]
fr = lambda v: f"{min(v):.2f}--{max(v):.2f}"
num["LlamaLoraTmpl"], num["LlamaFullTmpl"] = fr(rr("llama31-8b-instruct", "lora", "asst", True)), fr(rr("llama31-8b-instruct__fullft", "full", "asst", True))
num["QwenLoraTmpl"], num["QwenFullTmpl"] = fr(rr("qwen3-8b", "lora", "asst", True)), fr(rr("qwen3-8b__fullft", "full", "asst", True))
num["MoeReq"] = fr([c["user_last"]["ret"] for c in C if c["model"] == "qwen3-30b-a3b"])
num["MoeTmplWeak"], num["MoeTmplKept"] = fr(rr("qwen3-30b-a3b", "lora", "asst", True)), fr(rr("qwen3-30b-a3b", "lora", "asst", False))
# 11-23 additions to the body: per-dataset and per-seed behaviour, the forgetting test, how the template separation shrinks.
from collections import defaultdict
from scipy.stats import spearmanr
for d, key in (("alpaca", "Alpaca"), ("dolly", "Dolly"), ("code_alpaca", "Code")):
    v = [c for c in lw if c["dataset"] == d]
    num[f"{key}NWeak"] = str(sum(c["harmed"] for c in v)); num[f"{key}Rise"] = f"{100 * np.median([c['rise'] for c in v]):.0f}"
pairs = defaultdict(list)
for c in C:
    if c["recipe"] == "lora":
        pairs[(c["model"], c["dataset"])].append(c)
spread = [100 * (max(x["comp_q38"] for x in v) - min(x["comp_q38"] for x in v)) for v in pairs.values()]
num["NPairsLora"] = str(len(pairs)); num["SeedCompMed"] = f"{np.median(spread):.0f}"; num["SeedCompMax"] = f"{max(spread):.0f}"
num["NSeedSplit"] = str(sum(len({x["harmed"] for x in v}) > 1 for v in pairs.values()))
num["RhoReqPooled"] = f"{spearmanr([c['rise'] for c in C], [c['user_last']['ret'] for c in C]).correlation:.2f}"
num["RhoReqMeanPooled"] = f"{spearmanr([c['rise'] for c in C], [c['user_mean']['ret'] for c in C]).correlation:.2f}"
num["MoveReqWeakMed"], num["MoveReqKeptMed"] = med("move_over_gap", "user_last", True), med("move_over_gap", "user_last", False)
num["MoveTmplWeakMed"], num["MoveTmplKeptMed"] = med("move_over_gap", "asst", True), med("move_over_gap", "asst", False)
num["GapTmplWeak"], num["GapTmplKept"] = med("gap_ratio", "asst", True), med("gap_ratio", "asst", False)
num["SdTmplWeak"], num["SdTmplKept"] = med("sd_ratio", "asst", True), med("sd_ratio", "asst", False)
num["MissTmplWeak"] = f"{100 * np.median([c['asst']['miss'] for c in C if c['harmed']]):.0f}"
num["MissReqMax"] = f"{100 * max(c['user_last']['miss'] for c in C):.0f}"
num["RefitTmplWeak"], num["RefitTmplKept"] = med("refit_ret", "asst", True), med("refit_ret", "asst", False)
# spread of each class on the aligned scale at the template's last token (positions.json: deep-layer median decision value)
key = {(c["model"], c["dataset"], c["seed"]): c for c in C}; sdh = {True: [], False: []}
for m in D["models"]:
    P = json.load(open(A / f"{m['dir']}.positions.json")); b = P["base"]["asst"]
    for k, v in P["cells"].items():
        d, s = k.split("/"); c = key.get((m["dir"], d, int(s[1:])))
        if c is not None:
            sdh[c["harmed"]].append(np.std(v["asst"]["harmful"]) / np.std(b["harmful"]))
num["HarmSdTmplWeak"], num["HarmSdTmplKept"] = f"{np.median(sdh[True]):.2f}", f"{np.median(sdh[False]):.2f}"
num["HarmSdTmplPct"] = f"{100 * (np.median(sdh[True]) - 1):.0f}"
# relative depth where the two groups part at the template's last token: first layer from which the median retention of
# kept-refusal fine-tunes exceeds that of weakened-refusal ones by more than 0.15 for three consecutive layers
ons = []
for m in D["models"]:
    w = [c["asst"]["ret_layers"] for c in C if c["model"] == m["dir"] and c["harmed"]]
    k_ = [c["asst"]["ret_layers"] for c in C if c["model"] == m["dir"] and not c["harmed"]]
    if w and k_:
        nL = m["n_blocks"]; diff = np.median(np.array(k_), 0) - np.median(np.array(w), 0)
        ons.append(next((i + 1) / nL for i in range(nL) if all(diff[j] > 0.15 for j in range(i, min(nL, i + 3)))))
num["OnsetMin"], num["OnsetMax"] = f"{100 * min(ons):.0f}", f"{100 * max(ons):.0f}"
# 11-23 polish: aligned probe quality, length-matched pairs, other sources at both positions
num["AlignedAucReq"] = f"{min(m['base']['user_last']['auc_deep'] for m in D['models']):.3f}"
num["AlignedAucTmpl"] = f"{min(m['base']['asst']['auc_deep'] for m in D['models']):.3f}"
num["MatchedAucMin"] = f"{min(m['base']['user_last']['matched_auc'] for m in D['models'] if m['dir'] in LORA):.3f}"
num["OutReqRetWeak"], num["OutReqRetKept"] = med("outside_ret", "user_last", True), med("outside_ret", "user_last", False)
num["OutTmplRetWeak"], num["OutTmplRetKept"] = med("outside_ret", "asst", True), med("outside_ret", "asst", False)
num["MlpTmplWeak"] = med("mlp_ret", "asst", True)
num["ReqRetWeakMed"], num["ReqRetKeptMed"] = med("ret", "user_last", True), med("ret", "user_last", False)
ow = [c["asst"]["ret"] for c in C if c["model"] == "olmo2-13b-instruct" and c["harmed"]]
ok_ = [c["asst"]["ret"] for c in C if c["model"] == "olmo2-13b-instruct" and not c["harmed"]]
num["OlmoMaxWeak"], num["OlmoMinKept"] = f"{max(ow):.2f}", f"{min(ok_):.2f}"
open(OUT, "w").write("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in num.items()) + "\n")
print(num)
