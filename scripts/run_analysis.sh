#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
python3 experiments/paper_numbers.py
python3 experiments/review_stats.py
python3 experiments/analyze_a1.py
python3 experiments/paper_tables.py
python3 experiments/paper_figures.py
