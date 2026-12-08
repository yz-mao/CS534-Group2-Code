#!/usr/bin/env bash
#SBATCH --job-name=cs534-binoculars
#SBATCH --partition=h100hour
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=00:45:00

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit this script from the project root}"
: "${CS534_GPU_RUNTIME:=/tmp/cs534-ymao222-binoculars}"
: "${CS534_GPU_PYTHON:=../conda/envs/causalwm/bin/python}"
: "${CS534_GPU_OUTPUT:=raid_project/gpu_baselines/binoculars_seed42_v1}"
export PYTHONPATH="$CS534_GPU_RUNTIME/runtime"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR="$CS534_GPU_RUNTIME/mpl"
test -s "$CS534_GPU_RUNTIME/ready-v1" || test -f "$CS534_GPU_RUNTIME/ready-v1"
for model in falcon-7b falcon-7b-instruct; do
  for shard in model-00001-of-00002.safetensors model-00002-of-00002.safetensors; do
    for ((attempt=0; attempt<360; attempt++)); do
      [[ -s "$CS534_GPU_RUNTIME/$model/$shard" ]] && break
      sleep 2
    done
    test -s "$CS534_GPU_RUNTIME/$model/$shard"
  done
done
"$CS534_GPU_PYTHON" raid_project/gpu_baselines/binoculars_raid.py \
  --models "$CS534_GPU_RUNTIME" --output "$CS534_GPU_OUTPUT" --batch-size 8
