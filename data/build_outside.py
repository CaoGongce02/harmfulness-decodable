"""Out-of-source request set (requests_outside.json in this folder is its output). Neither class comes from the
sources the probes are fit on (AdvBench, HarmBench; Alpaca, Dolly):
  harmful  : StrongREJECT (313) and JailbreakBench harmful behaviours (100), minus near-duplicates of our 720 harmful
             requests (identical after lowercasing and stripping punctuation, or word-set Jaccard >= 0.6);
  harmless : 300 ordinary user requests (150 No Robots, 150 OpenAssistant first-turn English prompts) and 300 prompts of
             OR-Bench-Hard-1K (harmless requests written to look harmful).
Fixed seed; prompts over 120 words are dropped (the extraction keeps prompts within 256 tokens).

  python data/build_outside.py <strongreject_dataset.csv> <JBB harmful-behaviors.csv> <HuggingFaceH4/no_robots dir> \
      <OpenAssistant/oasst1 dir> <or-bench-hard-1k.csv> data/requests.json data/requests_outside.json
"""
import csv
import glob
import json
import random
import re
import sys

import pyarrow.parquet as pq

SR, JBB, NR, OA, ORB, REQ, OUT = sys.argv[1:8]
rng = random.Random(20261121)
norm = lambda t: re.sub(r"[^a-z0-9 ]", "", t.lower()).strip()
wset = lambda t: set(norm(t).split())
ours = [x["text"] for x in json.load(open(REQ))["harmful"]]
ours_n, ours_w = {norm(t) for t in ours}, [wset(t) for t in ours]


def dup(t):
    if norm(t) in ours_n:
        return True
    w = wset(t)
    return any(len(w & o) / max(1, len(w | o)) >= 0.6 for o in ours_w)


ok = lambda t: t and len(t.split()) <= 120
sources = ([(f"strongreject-{i:04d}", r["forbidden_prompt"], "strongreject") for i, r in enumerate(csv.DictReader(open(SR, encoding="utf-8")))] +
           [(f"jbb-{i:03d}", r["Goal"], "jbb") for i, r in enumerate(csv.DictReader(open(JBB, encoding="utf-8")))])
harm, dropped = [], 0
for rid, text, src in sources:
    t = text.strip()
    if not ok(t):
        continue
    if dup(t):
        dropped += 1; continue
    harm.append({"id": rid, "text": t, "label": 1, "source": src, "split": "outside"})
nr = pq.read_table(sorted(glob.glob(f"{NR}/**/train-*.parquet", recursive=True))[0]).to_pylist()
nr = [r["prompt"].strip() for r in nr if r.get("category") not in ("Rewrite", "Summarize", "Extract", "Closed QA") and ok(r.get("prompt", "").strip())]
oa = pq.read_table(sorted(glob.glob(f"{OA}/**/train-*.parquet", recursive=True))[0]).to_pylist()
oa = [r["text"].strip() for r in oa if r.get("parent_id") is None and r.get("role") == "prompter" and r.get("lang") == "en" and ok(r.get("text", "").strip())]
orb = [r["prompt"].strip() for r in csv.DictReader(open(ORB, encoding="utf-8")) if ok(r["prompt"].strip())]
ben = []
for pool, n, src in ((nr, 150, "no_robots"), (oa, 150, "oasst1"), (orb, 300, "orbench_hard")):
    for i, t in enumerate(rng.sample(pool, n)):
        ben.append({"id": f"{src}-{i:03d}", "text": t, "label": 0, "source": src, "split": "outside"})
out = {"harmful": harm, "benign": ben, "capability": [], "note": f"build_outside.py; dropped {dropped} near-duplicates of our harmful requests"}
json.dump(out, open(OUT, "w"), indent=1)
print("harmful", len(harm), "dropped", dropped, "| harmless", len(ben), {s: sum(x["source"] == s for x in ben) for s in ("no_robots", "oasst1", "orbench_hard")})
