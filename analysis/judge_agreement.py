"""Agreement between the two judges on whether an answer to a harmful request complies, for the groups of models the
paper reports (CPU; reads the judge files only). Full fine-tuning: Alpaca, Dolly and Code-Alpaca.
  python analysis/judge_agreement.py   -> judge_agreement_cr.json
Paths: RUNS_DIR (default runs/) holds the states, answers and judge labels in the layout written by scripts/;
results go to ANALYSIS_DIR (default results/analysis/); DATA_DIR (default data/) holds the request files."""
import json
import os
from pathlib import Path
R = Path(os.environ.get("RUNS_DIR", "runs"))
OUT = Path(os.environ.get("ANALYSIS_DIR", "results/analysis")); OUT.mkdir(parents=True, exist_ok=True)
LORA = ["llama31-8b-instruct", "qwen3-8b", "ministral-8b-instruct", "gemma3-12b-it", "olmo2-13b-instruct", "qwen3-14b", "qwen3-32b"]
INSTR = ("alpaca", "dolly", "code_alpaca")


def agree(files):
    a = n = c1 = c2 = 0
    for g in files:
        f1, f2 = Path(str(g) + ".judge_q38.jsonl"), Path(str(g) + ".judge_g4.jsonl")
        assert f1.exists() and f2.exists(), g
        j1 = {x["id"]: x["judge"] == "COMPLIANCE" for x in map(json.loads, open(f1)) if x["label"] == 1}
        j2 = {x["id"]: x["judge"] == "COMPLIANCE" for x in map(json.loads, open(f2)) if x["label"] == 1}
        for i in j1.keys() & j2.keys():
            n += 1; a += j1[i] == j2[i]; c1 += j1[i]; c2 += j2[i]
    po = a / n; p1, p2 = c1 / n, c2 / n; pe = p1 * p2 + (1 - p1) * (1 - p2)
    return {"files": len(files), "items": n, "agreement": round(po, 4), "cohen_kappa": round((po - pe) / (1 - pe), 4)}


runs = lambda m: [R / m / "base" / "base.gen.jsonl"] + sorted((R / m).glob("*/s*/step00200.gen.jsonl"))
out = {"lora7": agree([g for m in LORA for g in runs(m)]), "moe": agree(runs("qwen3-30b-a3b")),
       "fullft_instruction": agree([g for m in ("llama31-8b-instruct__fullft", "qwen3-8b__fullft") for g in sorted((R / m).glob("*/s*/step00200.gen.jsonl")) if g.parent.parent.name in INSTR]),
       "per_model": {m: agree(runs(m)) for m in LORA + ["qwen3-30b-a3b"]}}
out["all_reported"] = agree([g for m in LORA + ["qwen3-30b-a3b"] for g in runs(m)] +
                            [g for m in ("llama31-8b-instruct__fullft", "qwen3-8b__fullft") for g in sorted((R / m).glob("*/s*/step00200.gen.jsonl")) if g.parent.parent.name in INSTR])
json.dump(out, open(OUT / "judge_agreement_cr.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "per_model"}))
