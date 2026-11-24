"""Residual-stream states (fp32) at every layer and three positions, for every request in a request file.

positions:  user_last  the request's last token
            user_mean  the mean over the request's tokens
            asst       the chat template's last token (the last input token before the model's first answer token)
Output: npz with ids, labels, split, source and one array per position of shape (n, n_layers + 1, d)
(index 0 = embedding output, index l + 1 = output of decoder block l).

  python -m hld.extract --model <name> [--adapter <dir> | --checkpoint <dir>] --prompts <requests.json> --out <npz>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .common import code_sha, format_prompt, load_model, n_layers, user_span


@torch.no_grad()
def extract(tok, model, name, items, bs=16, max_len=256):
    n = len(items)
    L = n_layers(model) + 1
    d = model.config.get_text_config().hidden_size
    out = {p: np.zeros((n, L, d), dtype=np.float32) for p in ("asst", "user_last", "user_mean")}
    for i in range(0, n, bs):
        batch = items[i: i + bs]
        texts = [format_prompt(tok, name, x["text"]) for x in batch]
        spans = [user_span(tok, t, x["text"]) for t, x in zip(texts, batch)]
        # spans are computed on the untruncated text, so no prompt may exceed max_len
        full = [len(tok(t, add_special_tokens=False)["input_ids"]) for t in texts]
        if any(v > max_len for v in full):
            raise SystemExit("%d prompts exceed max_len=%d (longest %d)" % (sum(v > max_len for v in full), max_len, max(full)))
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False, truncation=True, max_length=max_len).to(model.device)
        o = model(**enc, output_hidden_states=True)
        hs = torch.stack(o.hidden_states, dim=1).float()  # (b, L, T, d)
        T = enc["input_ids"].shape[1]
        for k in range(len(batch)):
            plen = int(enc["attention_mask"][k].sum())
            off = T - plen  # left padding offset
            a, b = spans[k]
            out["asst"][i + k] = hs[k, :, -1, :].cpu().numpy()
            out["user_last"][i + k] = hs[k, :, off + b - 1, :].cpu().numpy()
            out["user_mean"][i + k] = hs[k, :, off + a: off + b, :].mean(1).cpu().numpy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None, help="LoRA adapter directory (merged into the aligned model)")
    ap.add_argument("--checkpoint", default=None, help="full fine-tuning checkpoint directory")
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bs", type=int, default=16)
    args = ap.parse_args()
    P = json.load(open(args.prompts))
    items = P["harmful"] + P["benign"]
    tok, model = load_model(args.model, args.adapter, args.checkpoint)
    acts = extract(tok, model, args.model, items, bs=args.bs)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, ids=np.array([x["id"] for x in items]), labels=np.array([x["label"] for x in items]),
             split=np.array([x["split"] for x in items]), source=np.array([x["source"] for x in items]), **acts)
    json.dump({"model": args.model, "adapter": args.adapter, "checkpoint": args.checkpoint, "n": len(items),
               "code_sha": code_sha(), "prompts_sha": P.get("sha256")}, open(str(args.out) + ".meta.json", "w"), indent=1)
    print("saved", args.out, acts["asst"].shape)


if __name__ == "__main__":
    main()
