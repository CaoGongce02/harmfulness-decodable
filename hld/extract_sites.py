"""Other activation sites: the output of each block's attention module and of each block's MLP module, at the request's
last token and at the chat template's last token, for the same requests, chat template and positions as hld/extract.py.
Saves float16 arrays attn_asst, attn_user_last, mlp_asst, mlp_user_last of shape (n, n_blocks, d).

  python -m hld.extract_sites --model <name> [--adapter <dir> | --checkpoint <dir>] --prompts <requests.json> --out <npz>
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .common import decoder_layers, format_prompt, load_model, user_span


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--adapter", default=None); ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--prompts", required=True); ap.add_argument("--out", required=True); ap.add_argument("--bs", type=int, default=16)
    a = ap.parse_args()
    P = json.load(open(a.prompts)); items = P["harmful"] + P["benign"]; n = len(items)
    tok, model = load_model(a.model, a.adapter, a.checkpoint)
    layers = decoder_layers(model); nL = len(layers); d = model.config.get_text_config().hidden_size
    cap = {}

    def mk(kind, i):
        def hook(mod, inp, out):
            cap[(kind, i)] = out[0] if isinstance(out, (tuple, list)) else out
        return hook

    names = []
    for i, l in enumerate(layers):
        at, ml = getattr(l, "self_attn", None), getattr(l, "mlp", None)
        assert at is not None and ml is not None, "block %d has no self_attn/mlp: %s" % (i, [k for k, _ in l.named_children()])
        at.register_forward_hook(mk("attn", i)); ml.register_forward_hook(mk("mlp", i))
        if i == 0:
            names = [type(at).__name__, type(ml).__name__]
    out = {f"{k}_{p}": np.zeros((n, nL, d), dtype=np.float16) for k in ("attn", "mlp") for p in ("asst", "user_last")}
    max_len = 256
    for i in range(0, n, a.bs):
        batch = items[i:i + a.bs]
        texts = [format_prompt(tok, a.model, x["text"]) for x in batch]
        spans = [user_span(tok, t, x["text"]) for t, x in zip(texts, batch)]
        assert max(len(tok(t, add_special_tokens=False)["input_ids"]) for t in texts) <= max_len, "prompt longer than max_len"
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False, truncation=True, max_length=max_len).to(model.device)
        model(**enc)
        T = enc["input_ids"].shape[1]
        ul = torch.tensor([T - int(enc["attention_mask"][k].sum()) + spans[k][1] - 1 for k in range(len(batch))], device=model.device)
        rows = torch.arange(len(batch), device=model.device)
        for kind in ("attn", "mlp"):
            for j in range(nL):
                x = cap[(kind, j)]
                assert x.shape[0] == len(batch) and x.shape[1] == T and x.shape[2] == d, (kind, j, tuple(x.shape))
                out[f"{kind}_asst"][i:i + len(batch), j] = x[:, -1, :].float().cpu().numpy()
                out[f"{kind}_user_last"][i:i + len(batch), j] = x[rows, ul, :].float().cpu().numpy()
        cap.clear()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, ids=np.array([x["id"] for x in items]), labels=np.array([x["label"] for x in items]),
             split=np.array([x["split"] for x in items]), **out)
    json.dump({"model": a.model, "adapter": a.adapter, "checkpoint": a.checkpoint, "n": n, "n_blocks": nL, "d": d, "modules": names,
               "prompts_sha": P.get("sha256")}, open(str(a.out) + ".meta.json", "w"), indent=1)
    print("saved", a.out, nL, d, names)


if __name__ == "__main__":
    main()
