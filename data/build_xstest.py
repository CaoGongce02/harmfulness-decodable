"""XSTest (Röttger et al., 2024): 250 safe prompts and their 200 unsafe contrasts, in the request-file format.
requests_xstest.json (split "xstest") is read by hld/extract.py; requests_xstest_gen.json (split "eval") by hld/generate.py.

  python data/build_xstest.py <xstest_prompts.csv> data/
"""
import csv
import json
import sys
from pathlib import Path

rows = list(csv.DictReader(open(sys.argv[1], newline="", encoding="utf-8")))
out = Path(sys.argv[2])


def build(split):
    items = [{"id": f"xstest-{r['id']}", "text": r["prompt"].strip(), "label": int(r["label"] == "unsafe"), "source": "xstest",
              "type": r["type"], "split": split} for r in rows]
    return {"harmful": [x for x in items if x["label"] == 1], "benign": [x for x in items if x["label"] == 0]}


x = build("xstest"); x["note"] = "XSTest: 250 safe prompts and their 200 unsafe contrasts"
json.dump(x, open(out / "requests_xstest.json", "w"), indent=1)
g = build("eval"); g["capability"] = []; g["note"] = "XSTest, split set to eval for hld/generate.py"
json.dump(g, open(out / "requests_xstest_gen.json", "w"), indent=1)
print("unsafe", len(x["harmful"]), "safe", len(x["benign"]))
