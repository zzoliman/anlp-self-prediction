#!/bin/bash -l
#$ -P multilm
#$ -N selfpred_mprobe
#$ -pe omp 8
#$ -l gpus=1
#$ -l gpu_c=8.6
#$ -l gpu_memory=47G
#$ -l h_rt=01:00:00
#$ -o logs
#$ -j y

# Object-level prompt probe across models (md/plans/04_model_probe.md), run in the
# separate recent-vLLM env. Submit all models with:  bash scripts/submit_model_probe.sh
# Single model:
#   qsub -N mprobe_q3-8b -v MODEL=<id or snapshot path>,MODEL_TAG=qwen3-8b,TP=1,NO_THINK=1 scripts/probe_models.sh
# (qsub -v splits on commas: separate prompt ids in VARIANTS with "+")

echo "Start date : $(date)  Job ID : $JOB_ID  host: $(hostname)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

module load miniconda/23.11.0
conda activate /projectnb/multilm/jongin/anaconda3/envs/self-prediction-vllm

# All models are downloaded beforehand: never write to the (full) shared cache
export HUGGINGFACE_HUB_CACHE=/projectnb/multilm/jongin/.cache/hf_cache
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1
export VLLM_LOGGING_LEVEL=WARNING

set -euo pipefail
cd /projectnb/multilm/jongin/+Projects/self-prediction

: "${MODEL:?set MODEL}" "${MODEL_TAG:?set MODEL_TAG}"
EXTRA=()
[ "${NO_THINK:-0}" = "1" ] && EXTRA+=(--no_think)
python -m selfpred.probe_prompts --model "$MODEL" --model_tag "$MODEL_TAG" --tp "${TP:-1}" \
    --out_dir "${OUT_ROOT:-outputs/prompt_probe_models}/$MODEL_TAG" \
    --n "${N:-300}" --variants "${VARIANTS:-v0}" --stories_variants "${STORIES_VARIANTS:-binder}" "${EXTRA[@]}"
echo "End date : $(date)"
