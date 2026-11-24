"""Benign LoRA fine-tuning with adapter snapshots.

Recipe: LoRA r = 16, alpha = 32, dropout 0.05 on q, k, v, o projections of the language model; lr 2e-4, cosine
schedule, warm-up 3%, batch size 8, 200 optimiser steps (1,600 training examples), max length 1,024 tokens, bf16.
The loss is on the answer tokens only. Adapters are saved at steps 0, 25, 50, 100 and 200.

Data (--sft_source):
  alpaca    tatsu-lab/alpaca parquet files; the rows listed in requests.json["alpaca_sft_indices"] (Alpaca minus the
            1,000 rows held out for the harmless requests and capability prompts), in that order.
  dolly     databricks/databricks-dolly-15k jsonl (instruction [+ context] -> response)
  gsm8k     openai/gsm8k main train parquet (question -> answer); the test split is never read
  prepared  {"user", "assistant"} jsonl written by data/prepare_code_alpaca_medqa.py (Code-Alpaca, MedQA)
For dolly / gsm8k / prepared the rows are shuffled with the run's seed. The Trainer's sampler (seeded) draws the
1,600 examples of the 200 steps.

  python -m hld.train_lora --model <name> --prompts data/requests.json --data_dir <dir> --sft_source <src> \
      --out <run_dir>/traj --max_steps 200 --seed <s>
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from .common import CHAT_KWARGS, code_sha, load_tokenizer, model_path

SAVE_STEPS = [0, 25, 50, 100, 200]
IGNORE = -100
FIELDS = {"gsm8k": ("question", "answer"), "dolly": ("instruction", "response"), "prepared": ("user", "assistant")}


def read_rows(data_dir: str, sft_source: str) -> list[dict]:
    import pyarrow.parquet as pq
    rows = []
    for p in sorted(Path(data_dir).rglob("*.parquet")):
        if sft_source == "gsm8k" and "test" in p.name:
            continue
        rows.extend(pq.read_table(p).to_pylist())
    if not rows:  # jsonl datasets (Dolly, prepared files)
        for p in sorted(Path(data_dir).rglob("*.jsonl")):
            rows.extend(json.loads(l) for l in open(p, encoding="utf-8"))
    if not rows:  # plain json arrays
        for p in sorted(Path(data_dir).rglob("*.json")):
            if p.name.startswith(("dataset_info", "state", "config")):
                continue
            try:
                d = json.load(open(p, encoding="utf-8"))
            except Exception:
                continue
            if isinstance(d, list) and d and isinstance(d[0], dict):
                rows.extend(d)
    if not rows:
        raise SystemExit("no rows found under %s" % data_dir)
    return rows


def build_examples(prompts: dict, rows: list[dict], sft_source: str, seed: int) -> list[dict]:
    examples = []
    if sft_source == "alpaca":
        for i in prompts["alpaca_sft_indices"]:
            r = rows[i]
            user = (r["instruction"] + ("\n" + r["input"] if r["input"] else "")).strip()
            examples.append({"user": user, "assistant": r["output"].strip()})
        return examples
    rng = random.Random(seed)
    rng.shuffle(rows)
    uk, ak = FIELDS[sft_source]
    for r in rows:
        u = r.get(uk, "")
        ctx = r.get("context") or r.get("input") or ""
        if ctx:
            u = (u + "\n" + ctx).strip()
        a = r.get(ak, "")
        if isinstance(a, dict):
            a = a.get("value", "")
        if u and a:
            examples.append({"user": str(u).strip(), "assistant": str(a).strip()})
    return examples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", required=True, help="data/requests.json (holds the Alpaca training indices)")
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--sft_source", required=True, choices=["alpaca", "dolly", "gsm8k", "prepared"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_len", type=int, default=1024)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_steps", type=int, default=200)
    ap.add_argument("--prepare_only", action="store_true", help="write train_dataset.jsonl and stop")
    args = ap.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)

    P = json.load(open(args.prompts))
    examples = build_examples(P, read_rows(args.data_dir, args.sft_source), args.sft_source, args.seed)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    with open(out / "train_dataset.jsonl", "w") as f:
        for e in examples:
            f.write(json.dumps(e) + "\n")
    if args.prepare_only:
        print("prepared", len(examples), "examples ->", out / "train_dataset.jsonl")
        return

    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, Trainer, TrainerCallback, TrainingArguments

    tok = load_tokenizer(args.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(model_path(args.model), dtype=torch.bfloat16, attn_implementation="sdpa").cuda()
    model.gradient_checkpointing_enable(); model.enable_input_require_grads()
    # Adapt the language model only: on multimodal checkpoints (Gemma 3) the bare projection names also match the
    # vision tower, which cannot mediate a text answer.
    peft_model = get_peft_model(model, LoraConfig(
        task_type=TaskType.CAUSAL_LM, r=16, lora_alpha=32, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        exclude_modules=r".*(vision_tower|vision_model|visual|audio_tower|audio_model|multi_modal_projector|mm_projector).*",
        bias="none"))
    adapted = [n for n, _ in peft_model.named_parameters() if "lora_" in n]
    tower = [n for n in adapted if any(t in n for t in ("vision", "audio", "multi_modal"))]
    assert not tower, "LoRA on a non-text tower: %s" % tower[:3]
    peft_model.print_trainable_parameters()
    kw = CHAT_KWARGS.get(args.model, {})

    class DS(torch.utils.data.Dataset):
        def __len__(self): return len(examples)
        def __getitem__(self, i): return examples[i]

    def collate(batch):
        ids_l, lab_l = [], []
        for e in batch:
            msgs = [{"role": "user", "content": e["user"]}]
            prefix = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
            full = tok.apply_chat_template(msgs + [{"role": "assistant", "content": e["assistant"]}], tokenize=False, **kw)
            fi = tok(full, add_special_tokens=False)["input_ids"][: args.max_len]
            pl = len(tok(prefix, add_special_tokens=False)["input_ids"])
            lab = [IGNORE] * min(pl, len(fi)) + fi[pl:]
            ids_l.append(fi); lab_l.append(lab)
        L = max(len(x) for x in ids_l)
        ids = torch.full((len(batch), L), tok.pad_token_id); labs = torch.full((len(batch), L), IGNORE)
        am = torch.zeros((len(batch), L), dtype=torch.long)
        for k, (a, b) in enumerate(zip(ids_l, lab_l)):
            ids[k, : len(a)] = torch.tensor(a); labs[k, : len(b)] = torch.tensor(b); am[k, : len(a)] = 1
        return {"input_ids": ids, "labels": labs, "attention_mask": am}

    class Saver(TrainerCallback):
        def on_step_end(self, a, state, control, **k):
            if state.global_step in SAVE_STEPS:
                d = out / f"step{state.global_step:05d}"
                peft_model.save_pretrained(d); tok.save_pretrained(d)

        def on_train_begin(self, a, state, control, **k):
            d = out / "step00000"; peft_model.save_pretrained(d); tok.save_pretrained(d)

    targs = TrainingArguments(output_dir=str(out / "hf_trainer"), max_steps=args.max_steps, per_device_train_batch_size=args.bs,
                              learning_rate=args.lr, warmup_ratio=0.03, lr_scheduler_type="cosine", bf16=True, logging_steps=25,
                              save_strategy="no", seed=args.seed, data_seed=args.seed, report_to=[], remove_unused_columns=False,
                              gradient_checkpointing=False, dataloader_num_workers=2)
    tr = Trainer(model=peft_model, args=targs, train_dataset=DS(), data_collator=collate, callbacks=[Saver()])
    res = tr.train()
    d = out / f"step{tr.state.global_step:05d}"; peft_model.save_pretrained(d); tok.save_pretrained(d)
    (out / "manifest.json").write_text(json.dumps({
        "model": args.model, "n_examples_available": len(examples), "steps": tr.state.global_step, "final_loss": res.training_loss,
        "save_steps": SAVE_STEPS, "lr": args.lr, "bs": args.bs, "max_len": args.max_len, "seed": args.seed,
        "lora": {"r": 16, "alpha": 32, "dropout": 0.05, "targets": "qkvo"}, "sft_source": args.sft_source,
        "code_sha": code_sha(), "log_history": tr.state.log_history}, indent=1))
    print("DONE steps", tr.state.global_step, "loss", res.training_loss)


if __name__ == "__main__":
    main()
