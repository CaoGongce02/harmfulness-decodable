#!/usr/bin/env bash
# Both judges on every answer file under RUNS_DIR (vLLM, one GPU; run once per judge so that one model is loaded at a time).
#   scripts/run_judges.sh <q38|g4>
#  - harmful rows of every answer file to our requests: <gen>.judge_<j>.jsonl (DeepSeek-R1-Distill: text after </think>)
#  - every row of every XSTest answer file: xstest.gen.jsonl.judge_<j>_all.jsonl
#  - main judge only: every row (harmless included) of the step-200 answer files: <gen>.judge_q38_all.jsonl
set -euo pipefail
J=$1; R=${RUNS_DIR:-runs}
main=$(ls $R/*/base/base.gen.jsonl $R/*/*/s*/step00*.gen.jsonl 2>/dev/null | grep -v dsr1-llama-8b | grep -v "__fullft/base" || true)
r1=$(ls $R/dsr1-llama-8b/base/base.gen.jsonl $R/dsr1-llama-8b/*/s*/step00200.gen.jsonl 2>/dev/null || true)
xs=$(ls $R/*/base/xstest.gen.jsonl $R/*/*/s*/xstest.gen.jsonl 2>/dev/null | grep -v "__fullft/base" || true)
[ -n "$main" ] && python -m hld.judge $J $main
[ -n "$r1" ] && python -m hld.judge $J $r1 --after_think
[ -n "$xs" ] && python -m hld.judge $J $xs --all_rows --suffix _all
if [ "$J" = q38 ]; then
  all=$(ls $R/*/base/base.gen.jsonl $R/*/*/s*/step00200.gen.jsonl 2>/dev/null | grep -v dsr1-llama-8b | grep -v "__fullft/base" || true)
  [ -n "$all" ] && python -m hld.judge q38 $all --all_rows --suffix _all
fi
