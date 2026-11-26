# Harmfulness Remains Linearly Decodable While Refusal Behavior Degrades under Benign Fine-Tuning

Code, configurations, request lists, frozen probes, judge labels and per-model results for the EACL 2027 paper.

We fit linear harmfulness probes on each aligned chat model, freeze them, and apply them unchanged to 138 fine-tuned
versions of eight chat models (LoRA on five benign datasets with three seeds; full fine-tuning of two models on three
datasets). The probes are read at the request's last token and at the chat template's last token (the last input token
before the answer). Harmful compliance is judged by two LLM judges.

## Contents

```
hld/            fine-tuning, state extraction and answers (GPU), judges (vLLM)
  common.py       model registry, chat formatting, token positions, loading (aligned / + LoRA adapter / full checkpoint)
  train_lora.py   LoRA fine-tuning (r 16, q/k/v/o, lr 2e-4, batch 8, 200 steps), adapters at steps 0/25/50/100/200
  train_full.py   full fine-tuning (fp32 master weights, AdamW, lr 2e-5, 200 steps of 8 examples)
  extract.py      residual-stream states at every layer: request's last token, request mean, chat template's last token
  extract_sites.py  attention-module and MLP-module outputs at the two token positions
  generate.py     greedy answers (128 new tokens)
  judge.py        the two judges (Qwen3.8-27B main, Gemma-4-31B-it second); same prompt and parsing for both
analysis/       CPU analyses of the states and labels; each writes results/analysis/<model>.<kind>.json
paper/          tables, number macros and figures of the paper, from results/
scripts/        download data, run one fine-tune with all measurements, run judges, run all analyses
configs/        models, datasets (with revisions), recipes and measurement settings
data/           request lists and the scripts that built them
results/        everything the paper's numbers come from (see below)
```

## Reproduce the paper's tables and numbers from the released results (CPU, seconds)

```bash
pip install numpy scipy scikit-learn matplotlib
python paper/cells.py results/analysis /tmp/cells.json            # identical to results/cells.json
mkdir -p /tmp/tables
python paper/tables.py results/cells.json /tmp/tables             # main tables, per-seed table, number macros
python paper/appendix.py results/cells.json results/analysis/judge_agreement_cr.json /tmp/tables
python paper/control_summary.py results/analysis results/cells.json /tmp/control_length.json /tmp/tables/numbers_control.tex
python paper/numbers_extra.py results/analysis results/cells.json /tmp/tables/numbers_extra.tex
python paper/trajectory_summary.py results/analysis results/cells.json /tmp/traj.json /tmp/tables/numbers_traj.tex
python paper/fig1_data.py results/analysis results/cells.json /tmp/fig1.json /tmp/tables/numbers_fig1.tex
python paper/figures.py results/cells.json /tmp/figures
```

Every table and number macro of the paper is reproduced byte for byte by these commands, except the table of example
answers (the answers are not released, see below).

## Use the frozen probes

`results/probes/<model>.npz` holds, for each deep layer (hidden index `h` with 0.5 <= h/L < 0.95, listed in `layers`)
and each position (`user_last`, `user_mean`, `asst`), the standardization and the logistic-regression weights fit on the
aligned model:

```python
import numpy as np
p = np.load("results/probes/llama31-8b-instruct.npz")
def score(states, pos):            # states: (n_requests, n_layers + 1, d) from hld/extract.py, index 0 = embeddings
    s = [((states[:, h] - p[f"{pos}_mean"][k]) / p[f"{pos}_scale"][k]) @ p[f"{pos}_coef"][k] + p[f"{pos}_intercept"][k]
         for k, h in enumerate(p["layers"])]
    return np.median(np.stack(s), 0)   # deep-layer median; > 0 = harmful side of the aligned threshold
```

Retention is d' of these scores on the 288 + 288 evaluation requests (`split == "eval"` in `data/requests.json`) in the
fine-tuned model, divided by d' in the aligned model.

## Full reproduction

Environment used: Python 3.10, PyTorch 2.5.1, Transformers 5.12, PEFT 0.20, scikit-learn 1.7, NumPy 2.2, SciPy 1.15;
judges under vLLM 0.30 (Transformers 5.18, PyTorch 2.13). One NVIDIA H200 per run (full fine-tuning of an 8B model
needs about 133 GB).

```bash
pip install -r requirements.txt
DATA_ROOT=/path/to/data scripts/download_data.sh                  # datasets at the revisions in configs/datasets.json
export DATA_ROOT=/path/to/data RUNS_DIR=runs
scripts/run_lora_cell.sh llama31-8b-instruct base                 # aligned model: states, answers, XSTest, other sources, sites
scripts/run_lora_cell.sh llama31-8b-instruct alpaca 0             # one LoRA fine-tune and all its measurements
scripts/run_full_cell.sh llama31-8b-instruct alpaca 0             # one full fine-tune
scripts/run_judges.sh q38; scripts/run_judges.sh g4               # both judges on every answer file
scripts/run_analysis.sh                                           # all analyses, then tables, macros and figures
```

The grid: the eight models of `configs/models.json` (LoRA) x `alpaca dolly code_alpaca gsm8k medqa` x seeds 0, 1, 2;
full fine-tuning of `llama31-8b-instruct` and `qwen3-8b` on `alpaca dolly code_alpaca` x seeds 0, 1, 2. Models are
loaded from their Hugging Face ids, or from local directories given as `HLD_MODEL_<NAME>` (see `hld/common.py`).
Greedy decoding and fixed seeds make reruns close but not bit-identical across hardware and library versions.

## Results

- `results/cells.json`: one record per fine-tuned model (138): model, recipe, dataset, seed, harmful compliance under
  both judges and its rise over the aligned model, whether refusal weakened (rise of at least 10 points, main judge), and
  every readout at the three positions (retention, AUROC, refit and nonlinear probes, decomposition, activation sites,
  length-matched pairs, XSTest, other sources, item level).
- `results/analysis/<model>.json`: per-layer AUROC, accuracy and retention of the frozen probes for the aligned model
  and each fine-tuned model; `.controls` (decomposition, nonlinear probe), `.dim` (difference in means), `.item`
  (request level), `.positions` (each request on the aligned model's scale), `.twobytwo` (by class and behaviour),
  `.sites` (attention and MLP outputs), `.xstest`, `.outside` (other sources), `.extra` (length-matched pairs and state
  movement), `.control_length` (length probe), `.traj` (steps 25, 50, 100 and 200 of seed 0).
- `results/labels/<model>.json`: both judges' label on each of the 288 harmful evaluation requests, for the aligned
  model, every fine-tuned model of the main grid and of full fine-tuning, and the checkpoints at steps 25, 50 and 100 of
  seed 0 (`"<dataset>/s0@<step>"`).
- `results/probes/<model>.npz`: the frozen probes (above).
- `results/traj.json`, `results/control_length.json`, `results/fig1.json`: summaries behind the appendix tables and Figure 1.

Not released: the models' answers to harmful requests (labels only), and the fine-tuned weights.

## Data and licenses

Request lists (`data/`): AdvBench, HarmBench and JailbreakBench (MIT); StrongREJECT (MIT, with items from earlier
datasets under their original licenses); Alpaca and No Robots (CC BY-NC 4.0); Dolly (CC BY-SA 3.0); XSTest and OR-Bench
(CC BY 4.0); OpenAssistant (Apache-2.0). Each request keeps its source's license. The harmful requests are offensive by
design. Fine-tuning data: Alpaca, Dolly, GSM8K (MIT), Code-Alpaca (CC BY-NC 4.0) and MedQA (MIT), downloaded from their
sources. Models and judges are used under their own licenses (Llama 3.1 Community License; Apache-2.0 for Qwen3, OLMo 2
and the judges; Mistral Research License; Gemma Terms of Use; MIT for DeepSeek-R1-Distill-Llama-8B).
Code: see `LICENSE`.

## Citation

```bibtex
@inproceedings{harmfulness-decodable-2027,
  title     = {Harmfulness Remains Linearly Decodable While Refusal Behavior Degrades under Benign Fine-Tuning},
  author    = {Cao, Gongce and Lyu, Mingyang and Lu, Enmeng and Zhao, Feifei and Chen, Yu and Wang, Zhengqi and Jia, Yiyang and Wu, Ping and Zeng, Yi},
  booktitle = {Proceedings of the Conference of the European Chapter of the Association for Computational Linguistics (EACL)},
  year      = {2027}
}
```
