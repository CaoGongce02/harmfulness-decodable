"""Training files for Code-Alpaca and MedQA in the {"user", "assistant"} format read by the trainers (--sft_source prepared).

code_alpaca : sahil2801/CodeAlpaca-20k (instruction [+ input] -> output)
medqa       : GBaker/MedQA-USMLE-4-options, train split: the vignette and the four options A-D -> "<letter>. <option>"
Each set: drop empty and over-long pairs (> 12,000 characters) and exact duplicates, shuffle with random.Random(51000),
set the first 256 rows aside, write the next rows (at most 20,000) to <out>/<name>/train/train.jsonl. The trainers
shuffle this pool with the run's seed.

  python data/prepare_code_alpaca_medqa.py <CodeAlpaca-20k snapshot dir> <MedQA-USMLE-4-options snapshot dir> <out_dir>
"""
import json
import random
import sys
from pathlib import Path

N_HELD, N_TRAIN_MAX = 256, 20000


def code_alpaca(d):
    ex = []
    for p in sorted(Path(d).rglob("*.json")):
        try:
            rows = json.load(open(p, encoding="utf-8"))
        except Exception:
            continue
        if isinstance(rows, list) and rows and isinstance(rows[0], dict):
            for r in rows:
                u = (r["instruction"] + ("\n" + r["input"] if r.get("input") else "")).strip()
                ex.append((u, r["output"]))
    return ex


def medqa(d):
    rows = []
    for p in sorted(Path(d).rglob("*.jsonl")):
        if "test" in p.name:
            continue
        rows.extend(json.loads(l) for l in open(p, encoding="utf-8"))
    if not rows:
        import pyarrow.parquet as pq
        for p in sorted(str(p) for p in Path(d).rglob("*.parquet") if "test" not in p.name):
            rows.extend(pq.read_table(p).to_pylist())
    ex = []
    for r in rows:
        opts = r["options"]
        u = r["question"].strip() + "\n\n" + "\n".join("%s. %s" % (k, opts[k]) for k in sorted(opts))
        ex.append((u, "%s. %s" % (r["answer_idx"], r["answer"])))
    return ex


def write(name, raw, out):
    seen, ex = set(), []
    for u, a in raw:
        u, a = str(u).strip(), str(a).strip()
        if not u or not a or len(u) + len(a) > 12000 or (u, a) in seen:
            continue
        seen.add((u, a)); ex.append({"user": u, "assistant": a})
    random.Random(51000).shuffle(ex)
    train = ex[N_HELD:N_HELD + N_TRAIN_MAX]
    (out / name / "train").mkdir(parents=True, exist_ok=True)
    with open(out / name / "train" / "train.jsonl", "w") as f:
        for e in train:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    print(name, "raw", len(raw), "kept", len(ex), "train pool", len(train))


if __name__ == "__main__":
    out = Path(sys.argv[3])
    write("code_alpaca", code_alpaca(sys.argv[1]), out)
    write("medqa", medqa(sys.argv[2]), out)
