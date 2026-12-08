#!/usr/bin/env bash
#SBATCH --job-name=cs534-l2-timing
#SBATCH --partition=h100hour
#SBATCH --cpus-per-task=1
#SBATCH --mem=12G
#SBATCH --time=00:12:00

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit this script from the project root}"
: "${CS534_GPU_RUNTIME:=/tmp/cs534-ymao222-binoculars}"
: "${CS534_GPU_PYTHON:=../conda/envs/causalwm/bin/python}"
export PYTHONPATH="$CS534_GPU_RUNTIME/runtime"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$CS534_GPU_PYTHON" raid_project/gpu_baselines/benchmark_matched_l2.py \
  --output raid_project/gpu_baselines/l2_timing_seed42_v1 --batch-size 8
