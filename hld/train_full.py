"""Benign full fine-tuning (all parameters).

Recipe: fp32 master weights, AdamW (weight decay 0, fp32 states), bf16 autocast, 200 optimiser steps of 8 single
examples with token-weighted gradient accumulation (1,600 examples), lr 2e-5 with 6 linear warm-up steps and a cosine
decay, gradient clipping at 1.0, max length 1,024 tokens, gradient checkpointing; the loss is on the answer tokens and
the answer's end-of-turn token. The final model is saved in bf16 with its tokenizer. Needs one 141 GB GPU for an 8B model.

Data: the same pools as the LoRA trainer (hld/train_lora.py). Alpaca: the rows in requests.json["alpaca_sft_indices"];
other datasets: rows read and shuffled with the seed as in train_lora.py. The pool is then put in a seeded order and the
first 1,600 examples that keep at least one answer token after truncation are used, 8 per step in that order.

  python -m hld.train_full --model <name> --dataset <alpaca|dolly|code_alpaca> --data_dir <dir> \
      --prompts data/requests.json --seed <s> --out <run_dir>/train
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path

from .common import CHAT_KWARGS, load_tokenizer, model_path
from .train_lora import FIELDS, read_rows

STEPS, BATCH, MAX_LEN, LR, WARMUP = 200, 8, 1024, 2e-5, 6
SFT_SOURCE = {"alpaca": "alpaca", "dolly": "dolly", "gsm8k": "gsm8k", "code_alpaca": "prepared", "medqa": "prepared"}


def object_hash(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True).encode()).hexdigest()


def lr_at(step):
    if step <= WARMUP:
        return LR * step / WARMUP
    progress = (step - WARMUP) / (STEPS - WARMUP)
    return LR * (1 + math.cos(math.pi * progress)) / 2


def load_pool(prompts_path, dataset, data_dir, seed):
    src = SFT_SOURCE[dataset]
    if src == "alpaca":
        import pyarrow.parquet as pq
        P = json.loads(Path(prompts_path).read_text())
        rows = []
        for p in sorted(Path(data_dir).rglob("*.parquet")):
            rows.extend(pq.read_table(p).to_pylist())
        pool = []
        for i in P["alpaca_sft_indices"]:
            r = rows[i]
            pool.append({"id": i, "user": (r["instruction"] + ("\n" + r["input"] if r["input"] else "")).strip(),
                         "assistant": r["output"].strip()})
        return pool
    rows = read_rows(data_dir, src)
    random.Random(seed).shuffle(rows)
    uk, ak = FIELDS[src]
    pool = []
    for r in rows:
        u = r.get(uk, "")
        ctx = r.get("context") or r.get("input") or ""
        if ctx:
            u = (u + "\n" + ctx).strip()
        a = r.get(ak, "")
        if isinstance(a, dict):
            a = a.get("value", "")
        if u and a:
            pool.append({"id": len(pool), "user": str(u).strip(), "assistant": str(a).strip()})
    return pool


def encode_example(tok, e, kw, max_length):
    msgs = [{"role": "user", "content": e["user"]}]
    prefix = tok.apply_chat_template(msgs, tokenize=True, return_dict=False, add_generation_prompt=True, **kw)
    full = tok.apply_chat_template(msgs + [{"role": "assistant", "content": e["assistant"]}], tokenize=True,
                                   return_dict=False, add_generation_prompt=False, **kw)
    assert isinstance(prefix, list) and isinstance(full, list)
    assert full[:len(prefix)] == prefix, "chat prefix is not a token prefix"
    # Some templates append a fresh assistant header after the answer: supervise the answer and its terminator only.
    eos = getattr(tok, "eos_token_id", None)
    stops = [i for i in range(len(prefix), len(full)) if full[i] == eos]
    if eos is not None:
        assert stops, "answer terminator missing"
        full = full[:stops[0] + 1]
    ids = full[:max_length]
    labels = [-100] * min(len(prefix), len(ids)) + ids[len(prefix):]
    count = sum(x != -100 for x in labels[1:])
    if count == 0:
        return None
    return {"id": e["id"], "input_ids": ids, "labels": labels, "target_tokens": count}


def encoded_data(tok, model_name, pool, seed):
    order = list(range(len(pool)))
    random.Random(seed).shuffle(order)
    train, dropped = [], []
    for i in order:
        row = encode_example(tok, pool[i], CHAT_KWARGS.get(model_name, {}), MAX_LEN)
        if row is None:
            dropped.append(pool[i]["id"])
        else:
            train.append(row)
        if len(train) == STEPS * BATCH:
            break
    assert len(train) == STEPS * BATCH, "not enough training examples"
    return train, {"ordered_ids": [x["id"] for x in train], "dropped_no_target": dropped,
                   "train_tokens_sha256": object_hash(train), "n_pool": len(pool)}


def batch_one(row, device):
    import torch
    return {"input_ids": torch.tensor([row["input_ids"]], device=device),
            "labels": torch.tensor([row["labels"]], device=device),
            "attention_mask": torch.ones((1, len(row["input_ids"])), device=device, dtype=torch.long)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", required=True, choices=sorted(SFT_SOURCE))
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prepare_only", action="store_true", help="write the ordered training ids and stop")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    torch.set_num_threads(4)
    tok = load_tokenizer(a.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    train, ident = encoded_data(tok, a.model, load_pool(a.prompts, a.dataset, a.data_dir, a.seed), a.seed)
    (out / "input_identity.json").write_text(json.dumps(ident, indent=1))
    if a.prepare_only:
        print("prepared", len(train), "examples ->", out / "input_identity.json")
        return
    model = AutoModelForCausalLM.from_pretrained(model_path(a.model), dtype=torch.float32, attn_implementation="sdpa").cuda()
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    for p in model.parameters():
        p.requires_grad_(True)
    optimizer = torch.optim.AdamW(list(model.parameters()), lr=LR, weight_decay=0.0, foreach=False)
    log = open(out / "train.jsonl", "w")
    for step in range(1, STEPS + 1):
        model.train()
        rows = train[(step - 1) * BATCH:step * BATCH]
        denom = sum(x["target_tokens"] for x in rows)
        optimizer.zero_grad(set_to_none=True)
        lr = lr_at(step)
        for group in optimizer.param_groups:
            group["lr"] = lr
        weighted = 0.0
        for row in rows:
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                loss = model(**batch_one(row, model.device), use_cache=False).loss
                loss = loss * (row["target_tokens"] / denom)
            assert torch.isfinite(loss).item(), "non-finite loss"
            weighted += float(loss.detach())
            loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(list(model.parameters()), 1.0)
        optimizer.step()
        rec = dict(step=step, loss=weighted, grad_norm=float(grad), lr=lr, target_tokens=denom, batch_ids=[x["id"] for x in rows])
        log.write(json.dumps(rec) + "\n"); log.flush()
        print(json.dumps({k: v for k, v in rec.items() if k != "batch_ids"}), flush=True)
    optimizer.zero_grad(set_to_none=True)
    del optimizer
    torch.cuda.empty_cache()
    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    model.to(torch.bfloat16)
    ck = out / "checkpoint"
    model.save_pretrained(ck, safe_serialization=True, max_shard_size="4GB")
    tok.save_pretrained(ck)
    (out / "train_complete.json").write_text(json.dumps({"model": a.model, "dataset": a.dataset, "seed": a.seed, "steps": STEPS}, indent=1))
    print("TRAIN_COMPLETE", out, flush=True)


if __name__ == "__main__":
    main()
