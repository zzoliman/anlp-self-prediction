#!/bin/bash -l
#$ -P multilm
#$ -N selfpred_fp32
#$ -pe omp 8
#$ -l gpus=1
#$ -l gpu_c=8.5
#$ -l gpu_memory=47G
#$ -l h_rt=04:00:00
#$ -o logs
#$ -j y

# fp32 reproducibility check of theta_0 object-level generation (HF generate, TF32 off, batch 1).
# Submit once per GPU type from the project root, e.g.
#   qsub -l gpu_type=A40 -v TAG=A40 scripts/fp32_check.sh
#   qsub -l gpu_type=L40 -v TAG=L40 scripts/fp32_check.sh
# Then compare:
#   python -m selfpred.fp32_check --mode compare \
#       --fp32_runs fp32_A40=outputs/qwen2.5-7b/fp32_check/A40/object_train_theta0_fp32.jsonl \
#                   fp32_L40=outputs/qwen2.5-7b/fp32_check/L40/object_train_theta0_fp32.jsonl

echo "Start date : $(date)  Job ID : $JOB_ID  host: $(hostname)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

module load miniconda/23.11.0
conda activate /projectnb/multilm/jongin/anaconda3/envs/self-prediction

# Qwen2.5-7B-Instruct is no longer in the shared cache: use our own (revision a09a354)
export HUGGINGFACE_HUB_CACHE=/projectnb/multilm/jongin/.cache/hf_cache
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1

set -euo pipefail
cd /projectnb/multilm/jongin/+Projects/self-prediction

: "${TAG:?set TAG (e.g. A40)}"
python -m selfpred.fp32_check --mode gen --out_dir "outputs/qwen2.5-7b/fp32_check/$TAG" --batch_size "${BS:-1}" ${LIMIT:+--limit $LIMIT}
echo "End date : $(date)"
