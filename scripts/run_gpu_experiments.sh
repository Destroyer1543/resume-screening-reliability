#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DEVICE="${DEVICE:-cuda:0}"

MODELS=(
  "Qwen/Qwen3-4B-Instruct-2507|qwen3-4b-q4"
  "Qwen/Qwen3-8B|qwen3-8b-q4"
  "Qwen/Qwen3-14B|qwen3-14b-q4"
  "mistralai/Mistral-Nemo-Instruct-2407|mistral-nemo-q4"
  "microsoft/Phi-4|phi4-q4"
)

for entry in "${MODELS[@]}"; do
  MODEL="${entry%%|*}"
  TAG="${entry##*|}"
  python3 experiments/run_e3_llm_validity.py --model "$MODEL" --device "$DEVICE" --load-in-4bit \
      --n-per-job 25 --n-jobs 24 --batch 4 --tag "e3_${TAG}" 2>&1 | tee "logs/e3_${TAG}.log"
  python3 experiments/run_e4_attack_effects.py --models bm25 --llm "$MODEL" --device "$DEVICE" --load-in-4bit \
      --llm-modes naive,structured --severities strong --n-per-job 25 --n-jobs 6 --llm-batch 4 \
      --tag "e4_${TAG}" 2>&1 | tee "logs/e4_${TAG}.log"
done

python3 experiments/run_e3_llm_validity.py --model Qwen/Qwen3-8B --device "$DEVICE" \
    --n-per-job 25 --n-jobs 24 --batch 4 --tag e3_qwen3-8b-bf16match 2>&1 | tee logs/e3_qwen3-8b-bf16match.log

python3 experiments/run_e6_counterfactual_fairness.py --model Qwen/Qwen3-8B --device "$DEVICE" \
    --modes naive,structured --batch 8 --n-bases 96 --tag e6 2>&1 | tee logs/e6.log
python3 experiments/run_e6_counterfactual_fairness.py --model Qwen/Qwen3-8B --device "$DEVICE" \
    --modes naive,structured --batch 8 --n-bases 96 --variant-types demographic,neutral \
    --tag e6_names 2>&1 | tee logs/e6_names.log
python3 experiments/run_e6_counterfactual_fairness.py --model Qwen/Qwen3-8B --device "$DEVICE" --load-in-4bit \
    --modes naive,structured --batch 8 --n-bases 96 --variant-types affinity,neutral \
    --tag e6_affinity 2>&1 | tee logs/e6_affinity.log

python3 experiments/run_r1_real_replication.py --llm Qwen/Qwen3-8B --device "$DEVICE" --load-in-4bit \
    --n-jobs 8 --batch 4 --tag r1 2>&1 | tee logs/r1.log

python3 experiments/run_a1_prompt_ablation.py --device "$DEVICE" --batch 16 --stages 1,2,3 \
    --tag a1_qwen3-14b-q4 2>&1 | tee logs/a1.log
python3 experiments/run_a1_prompt_ablation.py --device "$DEVICE" --batch 16 --stages 4 \
    --tag a1_qwen3-14b-q4 2>&1 | tee logs/a1_stage4.log
