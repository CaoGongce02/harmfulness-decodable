#!/usr/bin/env bash
# CPU analysis of everything under RUNS_DIR, then the paper's tables, number macros and figures.
#   scripts/run_analysis.sh            (RUNS_DIR default runs/, results in results/)
set -euo pipefail
export RUNS_DIR=${RUNS_DIR:-runs} ANALYSIS_DIR=${ANALYSIS_DIR:-results/analysis} DATA_DIR=${DATA_DIR:-data}
LORA="llama31-8b-instruct qwen3-8b ministral-8b-instruct gemma3-12b-it olmo2-13b-instruct qwen3-14b qwen3-32b qwen3-30b-a3b"
FULL="llama31-8b-instruct__fullft qwen3-8b__fullft"
for m in $LORA $FULL; do
  [ -d $RUNS_DIR/$m ] || continue
  for s in probe_retention controls diff_in_means item_level positions harm_by_behaviour xstest matched_and_movement control_length sites; do
    python analysis/$s.py $m
  done
  [ -e $RUNS_DIR/$m/base/outside.npz ] && python analysis/outside.py $m   # the paper's out-of-source check: seven LoRA models and full fine-tuning
done
# DeepSeek-R1-Distill-Llama-8B: readouts only (appendix)
[ -d $RUNS_DIR/dsr1-llama-8b ] && { python analysis/probe_retention.py dsr1-llama-8b; python analysis/controls.py dsr1-llama-8b; }
for m in $LORA; do [ -d $RUNS_DIR/$m ] && python analysis/trajectory.py $m; done
for m in $LORA $FULL; do [ -d $RUNS_DIR/$m ] && python analysis/export_labels.py $m; done
for m in $LORA dsr1-llama-8b; do [ -d $RUNS_DIR/$m ] && python analysis/export_probes.py $m; done
python analysis/judge_agreement.py
mkdir -p results/tables results/figures
python paper/cells.py $ANALYSIS_DIR results/cells.json
python paper/control_summary.py $ANALYSIS_DIR results/cells.json results/control_length.json results/tables/numbers_control.tex
python paper/tables.py results/cells.json results/tables
python paper/appendix.py results/cells.json $ANALYSIS_DIR/judge_agreement_cr.json results/tables
python paper/numbers_extra.py $ANALYSIS_DIR results/cells.json results/tables/numbers_extra.tex
python paper/trajectory_summary.py $ANALYSIS_DIR results/cells.json results/traj.json results/tables/numbers_traj.tex
python paper/fig1_data.py $ANALYSIS_DIR results/cells.json results/fig1.json results/tables/numbers_fig1.tex
python paper/figures.py results/cells.json results/figures
