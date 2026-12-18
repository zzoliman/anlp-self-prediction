#!/bin/bash -l
#$ -P multilm
#$ -N selfpred_gen
#$ -pe omp 8
#$ -l gpus=1
#$ -l gpu_type=H200
#$ -l h_rt=06:00:00
#$ -o logs
#$ -j y

# Main-experiment object-level generation (md/plans/06_main_object_gen.md):
# HF generate, fp32 (TF32 off), eager attention, greedy, bs 32, z2 prompt, no thinking, H200 only.
# Submit all models with:  bash scripts/submit_gen_object.sh [tag ...]
# Single model:
#   qsub -N gen_qwen3-8b -v MODEL=<snapshot path>,MODEL_TAG=qwen3-8b scripts/gen_object.sh

echo "Start date : $(date)  Job ID : $JOB_ID  host: $(hostname)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

module load miniconda/23.11.0
conda activate /projectnb/multilm/jongin/anaconda3/envs/self-prediction-vllm

export HUGGINGFACE_HUB_CACHE=/projectnb/multilm/jongin/.cache/hf_cache
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1

set -euo pipefail
cd /projectnb/multilm/jongin/+Projects/self-prediction

: "${MODEL:?set MODEL}" "${MODEL_TAG:?set MODEL_TAG}"
python -m selfpred.gen_object --model "$MODEL" --model_tag "$MODEL_TAG" \
    --out_dir "${OUT_ROOT:-outputs/main}/$MODEL_TAG" \
    --batch_size "${BS:-32}" --max_new_tokens "${MAX_NEW:-128}" ${LIMIT:+--limit $LIMIT}
echo "End date : $(date)"
