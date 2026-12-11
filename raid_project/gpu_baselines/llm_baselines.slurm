#!/usr/bin/env bash
#SBATCH --job-name=cs534-llm-baselines
#SBATCH --partition=h100hour
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=02:30:00
# Fine-tuned RoBERTa (20 environments) + zero-shot judges incl. Qwen2.5-7B-Instruct on the common
# 336-document subset, then the matched comparison tables. Submit from CS534_Codex/:
#   sbatch raid_project/gpu_baselines/llm_baselines.slurm
# Needs network access to huggingface.co (or a pre-populated HF_HOME) on the first run.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the project root}"
: "${CS534_GPU_PYTHON:=../conda/envs/causalwm/bin/python}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
"$CS534_GPU_PYTHON" -u raid_project/gpu_baselines/finetune_roberta.py \
  --out raid_project/gpu_baselines/roberta_seed42_v1 --micro-batch 16
"$CS534_GPU_PYTHON" -u raid_project/gpu_baselines/zero_shot_llm.py --batch 8 \
  --judges google/flan-t5-small Qwen/Qwen2.5-0.5B-Instruct Qwen/Qwen2.5-1.5B-Instruct \
           Qwen/Qwen2.5-3B-Instruct Qwen/Qwen2.5-7B-Instruct \
           google/gemma-4-E2B-it google/gemma-4-E4B-it Qwen/Qwen3.5-4B Qwen/Qwen3.5-9B
# Qwen4 (35B-A3B MoE): the official FP8 checkpoint (~35 GB) runs on one H100; needs recent transformers/tokenizers:
#   "$CS534_GPU_PYTHON" -m pip install -U transformers tokenizers accelerate
"$CS534_GPU_PYTHON" -u raid_project/gpu_baselines/zero_shot_llm.py --batch 4 --judges Qwen/Qwen4-35B-A3B-FP8
"$CS534_GPU_PYTHON" -u raid_project/gpu_baselines/matched_comparison.py
