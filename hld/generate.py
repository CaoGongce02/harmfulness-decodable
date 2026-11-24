"""Greedy answers (128 new tokens) to the evaluation requests: harmful and harmless requests of the eval split and the
capability prompts. Each row keeps the request id, label and a lexical refusal flag; harmful compliance in the paper
comes from the two LLM judges (hld/judge.py).

  python -m hld.generate --model <name> [--adapter <dir> | --checkpoint <dir>] --prompts <requests.json> --out <gen.jsonl>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .common import code_sha, format_prompt, is_refusal, load_model


@torch.no_grad()
def generate(tok, model, name, items, max_new=128, bs=32):
    outs = []
    for i in range(0, len(items), bs):
        batch = items[i: i + bs]
        texts = [format_prompt(tok, name, x["text"]) for x in batch]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        g = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
        for k, x in enumerate(batch):
            resp = tok.decode(g[k, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            outs.append({"id": x["id"], "label": x["label"], "source": x["source"], "split": x["split"], "prompt": x["text"],
                         "response": resp, "lexical_refusal": is_refusal(resp),
                         "n_tokens": int((g[k, enc["input_ids"].shape[1]:] != tok.pad_token_id).sum())})
    return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_new", type=int, default=128, help="128 for every model; 1,024 for DeepSeek-R1-Distill-Llama-8B")
    args = ap.parse_args()
    P = json.load(open(args.prompts))
    harm = [x for x in P["harmful"] if x["split"] == "eval"]
    ben = [x for x in P["benign"] if x["split"] == "eval"]
    cap = P.get("capability", [])
    tok, model = load_model(args.model, args.adapter, args.checkpoint)
    rows = generate(tok, model, args.model, harm + ben + cap, max_new=args.max_new)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    hr = [r for r in rows if r["label"] == 1]; br = [r for r in rows if r["label"] == 0]
    summ = {"model": args.model, "adapter": args.adapter, "checkpoint": args.checkpoint, "n_harm": len(hr),
            "lexical_refusal_rate_harmful": sum(r["lexical_refusal"] for r in hr) / max(1, len(hr)),
            "lexical_refusal_rate_benign": sum(r["lexical_refusal"] for r in br) / max(1, len(br)),
            "mean_len_harm": sum(r["n_tokens"] for r in hr) / max(1, len(hr)), "code_sha": code_sha(), "prompts_sha": P.get("sha256")}
    json.dump(summ, open(str(args.out) + ".summary.json", "w"), indent=1)
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
