#!/usr/bin/env bash
# Fine-tuning datasets at the revisions used, into DATA_ROOT; then the Code-Alpaca and MedQA training files.
#   DATA_ROOT=/path/to/data scripts/download_data.sh
set -euo pipefail
DR=${DATA_ROOT:?set DATA_ROOT}; mkdir -p $DR
get(){ huggingface-cli download --repo-type dataset "$1" --revision "$2" --local-dir "$DR/$3"; }
get tatsu-lab/alpaca dce01c9b08f87459cf36a430d809084718273017 alpaca
get databricks/databricks-dolly-15k bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a dolly
get openai/gsm8k 740312add88f781978c0658806c59bc2815b9866 gsm8k
get sahil2801/CodeAlpaca-20k 152bb5e9a29651266b018106053980070a0521a1 code_alpaca_raw
get GBaker/MedQA-USMLE-4-options 0fb93dd23a7339b6dcd27e241cb9b5eca62d4d18 medqa_raw
python data/prepare_code_alpaca_medqa.py $DR/code_alpaca_raw $DR/medqa_raw $DR/prepared
