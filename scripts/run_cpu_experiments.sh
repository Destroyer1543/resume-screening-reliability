#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
python3 scripts/fetch_corpora.py 2>&1 | tee logs/fetch_corpora.log
python3 src/fimc/real_corpus.py 2>&1 | tee logs/real_corpus.log
python3 experiments/run_e1_clean_validity.py 2>&1 | tee logs/e1.log
python3 experiments/run_c2_realism_check.py 2>&1 | tee logs/c2.log
python3 experiments/run_e2_parser_exposure.py 2>&1 | tee logs/e2.log
