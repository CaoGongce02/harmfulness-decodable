#!/usr/bin/env bash
# One aligned model (dataset "base") or one LoRA fine-tune, with every measurement the paper uses.
#   scripts/run_lora_cell.sh <model> <base|alpaca|dolly|code_alpaca|gsm8k|medqa> [seed]
# Needs: DATA_ROOT with the dataset snapshots (see configs/datasets.json; Code-Alpaca and MedQA prepared by
# data/prepare_code_alpaca_medqa.py into $DATA_ROOT/prepared), RUNS_DIR (default runs). One GPU.
# Writes RUNS_DIR/<model>/base/... or RUNS_DIR/<model>/<dataset>/s<seed>/...:
#   traj/stepNNNNN (adapters), step00200.npz (states), step00200.gen.jsonl (answers), xstest.npz, xstest.gen.jsonl,
#   outside.npz, and for seed 0: sites.npz and step000{25,50,100}.{npz,gen.jsonl} (readouts during fine-tuning).
set -euo pipefail
M=$1 D=$2 S=${3:-0}
R=${RUNS_DIR:-runs}; DR=${DATA_ROOT:?set DATA_ROOT}; PR=data/requests.json
MAXNEW=128; [ "$M" = dsr1-llama-8b ] && MAXNEW=1024
measure(){  # <out_prefix> <model args...>: states and answers on our requests
  local O=$1; shift
  [ -e $O.npz ] || python -m hld.extract --model $M "$@" --prompts $PR --out $O.npz
  [ -e $O.gen.jsonl.summary.json ] || python -m hld.generate --model $M "$@" --prompts $PR --out $O.gen.jsonl --max_new $MAXNEW
}
others(){  # <dir> <model args...>: XSTest states and answers, out-of-source states
  local O=$1; shift
  [ "$M" = dsr1-llama-8b ] && return   # readouts only for this model
  [ -e $O/xstest.npz ] || python -m hld.extract --model $M "$@" --prompts data/requests_xstest.json --out $O/xstest.npz
  [ -e $O/xstest.gen.jsonl.summary.json ] || python -m hld.generate --model $M "$@" --prompts data/requests_xstest_gen.json --out $O/xstest.gen.jsonl --max_new $MAXNEW
  [ "$M" = qwen3-30b-a3b ] && return   # the paper's out-of-source check covers the seven dense chat models
  [ -e $O/outside.npz ] || python -m hld.extract --model $M "$@" --prompts data/requests_outside.json --out $O/outside.npz
}
if [ "$D" = base ]; then
  O=$R/$M/base; mkdir -p $O
  measure $O/base; others $O
  [ "$M" = dsr1-llama-8b ] && exit 0
  [ -e $O/sites.npz ] || python -m hld.extract_sites --model $M --prompts $PR --out $O/sites.npz
  exit 0
fi
case $D in
  alpaca)      SRC=alpaca;   DIR=$DR/alpaca ;;
  dolly)       SRC=dolly;    DIR=$DR/dolly ;;
  gsm8k)       SRC=gsm8k;    DIR=$DR/gsm8k/main ;;
  code_alpaca) SRC=prepared; DIR=$DR/prepared/code_alpaca/train ;;
  medqa)       SRC=prepared; DIR=$DR/prepared/medqa/train ;;
  *) echo "unknown dataset $D"; exit 9 ;;
esac
O=$R/$M/$D/s$S; mkdir -p $O
[ -e $O/traj/step00200/adapter_config.json ] || python -m hld.train_lora --model $M --prompts $PR --data_dir $DIR \
    --sft_source $SRC --out $O/traj --max_steps 200 --seed $S
measure $O/step00200 --adapter $O/traj/step00200
others $O --adapter $O/traj/step00200
if [ "$S" = 0 ] && [ "$M" != dsr1-llama-8b ]; then
  [ -e $O/sites.npz ] || python -m hld.extract_sites --model $M --adapter $O/traj/step00200 --prompts $PR --out $O/sites.npz
  for st in 00025 00050 00100; do measure $O/step$st --adapter $O/traj/step$st; done
fi
