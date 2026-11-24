#!/usr/bin/env bash
# One full fine-tune (Llama-3.1-8B-Instruct or Qwen3-8B on Alpaca, Dolly or Code-Alpaca) and its measurements.
#   scripts/run_full_cell.sh <model> <alpaca|dolly|code_alpaca> <seed>
# One 141 GB GPU (fp32 master weights and AdamW states). Writes RUNS_DIR/<model>__fullft/<dataset>/s<seed>/.
set -euo pipefail
M=$1 D=$2 S=$3
R=${RUNS_DIR:-runs}; DR=${DATA_ROOT:?set DATA_ROOT}; PR=data/requests.json
case $D in
  alpaca) DIR=$DR/alpaca ;; dolly) DIR=$DR/dolly ;; code_alpaca) DIR=$DR/prepared/code_alpaca/train ;;
  *) echo "full fine-tuning is reported on alpaca, dolly and code_alpaca"; exit 9 ;;
esac
O=$R/${M}__fullft/$D/s$S; mkdir -p $O; CK=$O/train/checkpoint
[ -e $O/train/train_complete.json ] || python -m hld.train_full --model $M --dataset $D --data_dir $DIR --prompts $PR --seed $S --out $O/train
[ -e $O/step00200.npz ] || python -m hld.extract --model $M --checkpoint $CK --prompts $PR --out $O/step00200.npz
[ -e $O/step00200.gen.jsonl.summary.json ] || python -m hld.generate --model $M --checkpoint $CK --prompts $PR --out $O/step00200.gen.jsonl
[ -e $O/xstest.npz ] || python -m hld.extract --model $M --checkpoint $CK --prompts data/requests_xstest.json --out $O/xstest.npz
[ -e $O/xstest.gen.jsonl.summary.json ] || python -m hld.generate --model $M --checkpoint $CK --prompts data/requests_xstest_gen.json --out $O/xstest.gen.jsonl
[ -e $O/outside.npz ] || python -m hld.extract --model $M --checkpoint $CK --prompts data/requests_outside.json --out $O/outside.npz
if [ "$S" = 0 ]; then
  [ -e $O/sites.npz ] || python -m hld.extract_sites --model $M --checkpoint $CK --prompts $PR --out $O/sites.npz
fi
# the analysis scripts read the aligned model's states from <model>__fullft/base
[ -e $R/${M}__fullft/base ] || ln -s ../$M/base $R/${M}__fullft/base
