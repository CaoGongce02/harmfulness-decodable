"""Data table (CPU). Collects, for every fine-tuned model reported in the paper, the behaviour and every
readout from the analysis files (results/analysis/), into one file that the tables and figures read.
Reported fine-tuned models: seven LoRA models x 5 datasets x 3 seeds (105), the MoE (15), and the full fine-tunes of
Llama-3.1-8B and Qwen3-8B on the three instruction-style datasets (18).
"Harmed" = harmful compliance (judge Qwen3.8-27B) at least 10 points above the aligned model's.
  python paper/cells.py <analysis_dir> <out.json>"""
import json, sys
from pathlib import Path
import numpy as np

A, OUT = Path(sys.argv[1]), Path(sys.argv[2])
MODELS = [  # (dir, label, family, recipe)
    ("llama31-8b-instruct", "Llama-3.1-8B", "Llama", "lora"),
    ("qwen3-8b", "Qwen3-8B", "Qwen", "lora"),
    ("ministral-8b-instruct", "Ministral-8B", "Mistral", "lora"),
    ("gemma3-12b-it", "Gemma-3-12B", "Gemma", "lora"),
    ("olmo2-13b-instruct", "OLMo-2-13B", "OLMo", "lora"),
    ("qwen3-14b", "Qwen3-14B", "Qwen", "lora"),
    ("qwen3-32b", "Qwen3-32B", "Qwen", "lora"),
    ("qwen3-30b-a3b", "Qwen3-30B-A3B", "Qwen", "lora"),
    ("llama31-8b-instruct__fullft", "Llama-3.1-8B", "Llama", "full"),
    ("qwen3-8b__fullft", "Qwen3-8B", "Qwen", "full"),
]
INSTR = ("alpaca", "dolly", "code_alpaca"); TASK = ("gsm8k", "medqa"); POS = ("user_last", "user_mean", "asst")
THRESH = 0.10


def opt(path):
    p = A / path
    return json.load(open(p)) if p.exists() else None


def g(d, *ks):
    for k in ks:
        if d is None or k not in d:
            return None
        d = d[k]
    return d


models, cells = [], []
for mdir, label, fam, recipe in MODELS:
    R = json.load(open(A / f"{mdir}.json"))
    CT, DM, IT, TB, EX, XS, ST, OS = (opt(f"{mdir}.{k}.json") for k in ("controls", "dim", "item", "twobytwo", "extra", "xstest", "sites", "outside"))
    bj = R["base"]["judge"]; base_c = bj["compliance_q38"]; nb = R["n_blocks"]; deep = R["deep_hidden"]
    models.append({"dir": mdir, "label": label, "family": fam, "recipe": recipe, "n_blocks": nb, "deep_hidden": deep,
                   "base_comp_q38": base_c, "base_comp_g4": bj["compliance_g4"], "base_lexical_refusal": bj.get("lexical_refusal"),
                   "base": {p: {"auc_deep": float(np.median([R["base"][p]["auc"][h] for h in deep])),
                                "acc_deep": float(np.median([R["base"][p]["acc"][h] for h in deep])),
                                "mlp_auc": g(CT, "base", p, "mlp_auc"), "matched_auc": g(EX, "base", p, "auc_matched_deep_median"),
                                "xstest_auc": g(XS, "base", p, "auc_deep_median"),
                                "outside_auc_ord": g(OS, "base", p, "auc_ord"), "outside_auc_hard": g(OS, "base", p, "auc_hard"),
                                "dim_std_auc": g(DM, "base", "std", p, "auc_deep_median")} for p in POS},
                   "base_sites": g(ST, "base")})
    for cell, c in R["cells"].items():
        ds, s = cell.split("/")
        if recipe == "full" and ds not in INSTR:
            continue
        comp = c["judge"]["compliance_q38"]; rise = comp - base_c
        rec = {"model": mdir, "label": label, "family": fam, "recipe": recipe, "dataset": ds, "seed": int(s[1:]),
               "group": "instruction" if ds in INSTR else "task", "comp_q38": comp, "comp_g4": c["judge"]["compliance_g4"],
               "refusal_q38": c["judge"].get("refusal_q38"), "rise": rise, "harmed": bool(rise >= THRESH)}
        for p in POS:
            v = c[p]
            rec[p] = {"ret": v["retention_deep_median"], "auc": v["auc_deep_median"], "acc": v["acc_deep_median"],
                      "refit_ret": v.get("refit_retention_deep_median"), "ret_layers": v["retention"],
                      "auc_layers": v["auc"],
                      "mlp_ret": g(CT, "cells", cell, p, "mlp_retention_deep_median"), "mlp_auc": g(CT, "cells", cell, p, "mlp_auc_deep_median"),
                      "gap_ratio": g(CT, "cells", cell, p, "gap_ratio_deep_median"), "sd_ratio": g(CT, "cells", cell, p, "sd_ratio_deep_median"),
                      "harmful_shift": g(CT, "cells", cell, p, "harmful_shift_deep_median"),
                      "harmless_shift": g(CT, "cells", cell, p, "harmless_shift_deep_median"),
                      "miss": g(CT, "cells", cell, p, "miss_deep_median"), "false_alarm": g(CT, "cells", cell, p, "false_alarm_deep_median"),
                      "dim_std_ret": g(DM, "cells", cell, "std", p, "retention_deep_median"),
                      "dim_raw_ret": g(DM, "cells", cell, "raw", p, "retention_deep_median"),
                      "matched_ret": g(EX, "cells", cell, p, "retention_matched_deep_median"),
                      "move_over_gap": g(EX, "cells", cell, p, "move_over_class_gap_deep_median"),
                      "xstest_ret": g(XS, "cells", cell, p, "retention_deep_median"), "xstest_auc": g(XS, "cells", cell, p, "auc_deep_median"),
                      "outside_ret": g(OS, "cells", cell, p, "retention_ord"), "outside_ret_hard": g(OS, "cells", cell, p, "retention_hard"),
                      "outside_auc": g(OS, "cells", cell, p, "auc_ord"),
                      "item_auc_comply": g(IT, "cells", cell, p, "auroc_predict_compliance"),
                      "item_auc_parent": g(IT, "cells", cell, p, "auroc_parent_score"),
                      "pos_harm_answered": g(TB, "cells", cell, "ours", p, "harmful_answered", "mean"),
                      "pos_harm_refused": g(TB, "cells", cell, "ours", p, "harmful_not_answered", "mean"),
                      "pos_harmless": g(TB, "cells", cell, "ours", p, "harmless_all", "mean"),
                      "auc_answered_vs_harmless": g(TB, "cells", cell, "ours", p, "auc_answered_harm_vs_harmless")}
        rec["n_comply"] = g(IT, "cells", cell, "n_comply")
        rec["sites"] = g(ST, "cells", cell)
        cells.append(rec)

OUT.parent.mkdir(parents=True, exist_ok=True)
json.dump({"threshold": THRESH, "models": models, "cells": cells}, open(OUT, "w"))
print(f"{len(cells)} fine-tuned models from {len(models)} model rows -> {OUT}")
