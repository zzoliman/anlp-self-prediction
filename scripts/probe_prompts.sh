#!/bin/bash -l
#$ -P multilm
#$ -N selfpred_probe
#$ -pe omp 8
#$ -l gpus=1
#$ -l gpu_c=8.5
# vLLM 0.10.1.1 / torch cu126 has no kernels for Blackwell (RTXP6000, sm_120): whitelist GPU types
#$ -l gpu_type=L40S|A40|A6000|L40|RTX6000ada|H200
#$ -l gpu_memory=47G
#$ -l h_rt=00:20:00
#$ -o logs
#$ -j y

# Measures how often theta_0 echoes the given text for each object-level prompt variant.
# Submit from the project root:  qsub scripts/probe_prompts.sh

echo "Start date : $(date)  Job ID : $JOB_ID"
nvidia-smi -L

module load cuda/12.8
module load miniconda/23.11.0
conda activate /projectnb/multilm/jongin/anaconda3/envs/self-prediction

export HF_HOME=/projectnb/ivc-ml/SharedHuggingFaceCache
export TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1
export VLLM_LOGGING_LEVEL=WARNING

set -euo pipefail
cd /projectnb/multilm/jongin/+Projects/self-prediction

# e.g. qsub -v MODEL=Qwen/Qwen2.5-7B-Instruct,MODEL_TAG=qwen2.5-7b,VARIANTS=v0+w1+w4 scripts/probe_prompts.sh
# (separate prompt ids with "+": qsub -v splits on commas)
MODEL=${MODEL:-Qwen/Qwen2.5-7B-Instruct}
MODEL_TAG=${MODEL_TAG:-qwen2.5-7b}
python -m selfpred.probe_prompts --model "$MODEL" --out_dir "outputs/prompt_probe/$MODEL_TAG" \
    --n "${N:-300}" --variants "${VARIANTS:-v0+w1+w2+w3+w4}"
echo "End date : $(date)"
