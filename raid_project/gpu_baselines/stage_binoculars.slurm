#!/usr/bin/env bash
#SBATCH --job-name=cs534-bino-stage
#SBATCH --partition=h100hour
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=00:25:00

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit this script from the project root}"
: "${CS534_GPU_RUNTIME:=/tmp/cs534-ymao222-binoculars}"
: "${CS534_GPU_PYTHON:=../conda/envs/causalwm/bin/python}"
mkdir -p "$CS534_GPU_RUNTIME"
cd "$CS534_GPU_RUNTIME"
exec 9>stage.lock
flock -n 9
cd "$SLURM_SUBMIT_DIR"
"$CS534_GPU_PYTHON" -m pip install --no-cache-dir --target "$CS534_GPU_RUNTIME/runtime" \
  transformers==4.55.4 huggingface-hub==0.34.4 tokenizers==0.21.4 \
  safetensors==0.8.0 regex==2026.9.29 scikit-learn==1.7.2 scipy==1.15.3 \
  joblib==1.6.0 threadpoolctl==3.8.0 hf-xet==1.8.0 "numpy<2.3" psutil requests
"$CS534_GPU_PYTHON" -m pip install --no-cache-dir --no-deps --target "$CS534_GPU_RUNTIME/runtime" accelerate==1.10.1
export PYTHONPATH="$CS534_GPU_RUNTIME/runtime" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$CS534_GPU_PYTHON" -c "from transformers import FalconForCausalLM, AutoTokenizer; import accelerate"
"$CS534_GPU_PYTHON" -m unittest discover -s raid_project -p test_integrity.py -v
"$CS534_GPU_PYTHON" raid_project/gpu_baselines/binoculars_raid.py --check-inputs
cd "$CS534_GPU_RUNTIME"
pids=()
for spec in falcon-7b:ec89142b67d748a1865ea4451372db8313ada0d8 falcon-7b-instruct:8782b5c5d8c9290412416618f36a133653e85285; do
  model=${spec%:*}
  revision=${spec#*:}
  mkdir -p "$model"
  for file in config.json tokenizer.json tokenizer_config.json special_tokens_map.json generation_config.json model.safetensors.index.json model-00001-of-00002.safetensors model-00002-of-00002.safetensors; do
    [[ -s "$model/$file" ]] && continue
    (
      curl -fLsS --retry 3 --connect-timeout 15 \
        "https://huggingface.co/tiiuae/$model/resolve/$revision/$file" -o "$model/$file.part"
      mv "$model/$file.part" "$model/$file"
    ) &
    pids+=("$!")
  done
done
for pid in "${pids[@]}"; do wait "$pid"; done
for model in falcon-7b falcon-7b-instruct; do
  [[ $(stat -c %s "$model/model-00001-of-00002.safetensors") == 9950994832 ]]
  [[ $(stat -c %s "$model/model-00002-of-00002.safetensors") == 4483408144 ]]
done
touch ready-v1
