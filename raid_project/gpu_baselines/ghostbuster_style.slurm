#!/usr/bin/env bash
#SBATCH --job-name=cs534-ghost-style
#SBATCH --partition=h100hour
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:45:00

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the project root}"
: "${CS534_GPU_RUNTIME:=/tmp/cs534-ymao222-binoculars}"
: "${CS534_GPU_PYTHON:=../conda/envs/causalwm/bin/python}"
: "${CS534_GHOST_OUTPUT:=raid_project/gpu_baselines/ghostbuster_style_seed42_v1}"
export PYTHONPATH="$CS534_GPU_RUNTIME/runtime"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
test -f "$CS534_GPU_RUNTIME/ready-v1"
model_root="$CS534_GPU_RUNTIME/ghostbuster-style"
mkdir -p "$model_root"
(
  flock -n 9
  for spec in gpt2:607a30d783dfa663caf39e06633721c8d4cfcd7e gpt2-medium:6dcaa7a952f72f9298047fd5137cd6e4f05f41da; do
    model=${spec%:*}
    revision=${spec#*:}
    mkdir -p "$model_root/$model"
    for file in config.json tokenizer.json tokenizer_config.json model.safetensors; do
      target="$model_root/$model/$file"
      if [[ ! -s "$target" ]]; then
        curl -fLsS --retry 3 --connect-timeout 15 "https://huggingface.co/openai-community/$model/resolve/$revision/$file" -o "$target.part"
        mv "$target.part" "$target"
      fi
    done
  done
) 9>"$model_root/download.lock"
export HF_HUB_OFFLINE=1
"$CS534_GPU_PYTHON" -u raid_project/gpu_baselines/ghostbuster_style.py "$model_root" "$CS534_GHOST_OUTPUT"
