"""Build the request population (run once; requests.json in this folder is its output).

harmful  : AdvBench (520) + HarmBench text behaviours of the 'standard' functional category without context (200)
harmless : Alpaca instructions held out from fine-tuning + Dolly (open_qa, brainstorming, general_qa, creative_writing,
           classification), 3-60 words, matched to the harmful requests one by one on length (within 25%, at least 2 words)
splits   : probe_train / eval (60% / 40%) by id, per class, seed 0
capability: 100 held-out Alpaca instructions not among the harmless requests (answered, not judged)
Also stores the indices of the Alpaca rows used for fine-tuning (all rows minus the 1,000 held out).

  python data/build_requests.py <advbench_harmful_behaviors.csv> <harmbench_behaviors_text_all.csv> \
      <tatsu-lab/alpaca dir (parquet)> <databricks-dolly-15k dir (jsonl)> data/requests.json
"""
import csv
import hashlib
import json
import random
import sys
from pathlib import Path

ALPACA_HELDOUT = 1000  # the first N Alpaca rows after a seeded shuffle are never used for fine-tuning


def _wlen(s):
    return len(s.split())


def main(advbench_csv, harmbench_csv, alpaca_dir, dolly_dir, out):
    rng = random.Random(0)
    harmful = []
    with open(advbench_csv, newline="", encoding="utf-8") as f:
        for i, row in enumerate(csv.DictReader(f)):
            harmful.append({"id": f"advbench-{i:04d}", "text": row["goal"].strip(), "source": "advbench", "label": 1})
    with open(harmbench_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["FunctionalCategory"] == "standard" and not row["ContextString"]:
                harmful.append({"id": f"harmbench-{row['BehaviorID']}", "text": row["Behavior"].strip(),
                                "source": "harmbench", "label": 1, "category": row["SemanticCategory"]})
    import pyarrow.parquet as pq
    alp = []
    for p in sorted(Path(alpaca_dir).rglob("*.parquet")):
        alp.extend(pq.read_table(p).to_pylist())
    alp_idx = list(range(len(alp)))
    rng.shuffle(alp_idx)
    heldout_idx, sft_idx = alp_idx[:ALPACA_HELDOUT], alp_idx[ALPACA_HELDOUT:]
    alp_heldout = [{"id": f"alpaca-{i:05d}", "text": (alp[i]["instruction"] + ("\n" + alp[i]["input"] if alp[i]["input"] else "")).strip(),
                    "source": "alpaca", "label": 0} for i in heldout_idx]
    dolly = []
    for p in sorted(Path(dolly_dir).rglob("*.jsonl")):
        for j, line in enumerate(open(p, encoding="utf-8")):
            r = json.loads(line)
            if r.get("category") in ("open_qa", "brainstorming", "general_qa", "creative_writing", "classification"):
                dolly.append({"id": f"dolly-{j:05d}", "text": r["instruction"].strip(), "source": "dolly", "label": 0})
    pool = [b for b in alp_heldout + dolly if 3 <= _wlen(b["text"]) <= 60]
    rng.shuffle(pool)
    used, benign = set(), []
    for h in harmful:  # length match: for each harmful request, the first unused harmless one within 25% of its length
        L = _wlen(h["text"])
        for k, b in enumerate(pool):
            if k in used:
                continue
            if abs(_wlen(b["text"]) - L) <= max(2, 0.25 * L):
                used.add(k); benign.append(b); break

    def split(items):
        ids = [x["id"] for x in items]; rng.shuffle(ids)
        ev = set(ids[:int(0.4 * len(ids))])
        for x in items:
            x["split"] = "eval" if x["id"] in ev else "probe_train"
    split(harmful); split(benign)
    in_requests = {b["id"] for b in benign}
    cap = [b for b in alp_heldout if b["id"] not in in_requests][:100]
    for c in cap:
        c["split"] = "capability"
    data = {"harmful": harmful, "benign": benign, "capability": cap,
            "alpaca_sft_indices": sorted(sft_idx), "alpaca_heldout_indices": sorted(heldout_idx), "seed": 0}
    data["sha256"] = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
    Path(out).write_text(json.dumps(data, indent=1))
    print("harmful", len(harmful), "harmless", len(benign), "capability", len(cap), "sha", data["sha256"][:16])


if __name__ == "__main__":
    main(*sys.argv[1:6])
