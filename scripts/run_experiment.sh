#!/bin/bash -l
#$ -P multilm
#$ -N selfpred
#$ -pe omp 8
#$ -l gpus=1
#$ -l gpu_c=8.5
# vLLM 0.10.1.1 / torch cu126 has no kernels for Blackwell (RTXP6000, sm_120): whitelist GPU types
#$ -l gpu_type=L40S|A40|A6000|L40|RTX6000ada|H200
#$ -l gpu_memory=47G
#$ -l h_rt=01:00:00
#$ -o logs
#$ -j y
#$ -t 1-2

# Task 1: prefix-conditioned (mixed) SFT  + untrained theta_0 baseline
# Task 2: prefix-free SFT baseline
# The majority baseline is computed in the analysis step (no GPU needed).
#
# Submit from the project root:   mkdir -p logs && qsub scripts/run_experiment.sh
# Smoke test (tiny sizes):        qsub -v SMOKE=1 scripts/run_experiment.sh
# Override sizes / lr:            qsub -v N_TRAIN=500,LR=1e-4 scripts/run_experiment.sh

echo "=========================================================="
echo "Start date : $(date)"
echo "Job name : $JOB_NAME"
echo "Job ID : $JOB_ID  $SGE_TASK_ID"
echo "=========================================================="
nvidia-smi

module load cuda/12.8
module load miniconda/23.11.0
conda activate /projectnb/multilm/jongin/anaconda3/envs/self-prediction

export HF_HOME=/projectnb/ivc-ml/SharedHuggingFaceCache
export WANDB_PROJECT=self-prediction
export TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1
export VLLM_LOGGING_LEVEL=WARNING

set -euo pipefail
cd /projectnb/multilm/jongin/+Projects/self-prediction

# ---------------- config ----------------
MODEL=${MODEL:-Qwen/Qwen2.5-7B-Instruct}
MODEL_TAG=${MODEL_TAG:-qwen2.5-7b}
N_TRAIN=${N_TRAIN:-600}    # draft: 2000 (7B: ~1.5-1.8 s/step at bs 8x2 -> 600 prompts = 563 steps to fit 30 min)
N_VAL=${N_VAL:-200}        # draft: 500
N_TEST=${N_TEST:-500}      # draft: 1000 (per test domain)
LR=${LR:-2e-5}
BATCH=${BATCH:-8}             # per-device; 7B with bs16 OOMs on a 44GB A40
GRAD_ACCUM=${GRAD_ACCUM:-2}   # effective batch = BATCH * GRAD_ACCUM = 16 (draft)
MAX_STEPS=${MAX_STEPS:--1}
OUT_ROOT=${OUT_ROOT:-outputs}

if [ "${SMOKE:-0}" = "1" ]; then
    N_TRAIN=32; N_VAL=8; N_TEST=16; MAX_STEPS=${SMOKE_STEPS:-5}; OUT_ROOT=outputs_smoke
fi

TASK=${SGE_TASK_ID:-1}
case "$TASK" in
    1) COND=mixed;       EXTRA_PRE="--eval_untrained" ;;
    2) COND=prefix_free; EXTRA_PRE="" ;;
    *) echo "unknown task id $TASK"; exit 1 ;;
esac

ROOT=$OUT_ROOT/$MODEL_TAG/word
OUT=$ROOT/$COND
mkdir -p "$OUT"
rm -f "$OUT/timings.json"
echo "COND=$COND  OUT=$OUT  N_TRAIN=$N_TRAIN N_VAL=$N_VAL N_TEST=$N_TEST LR=$LR BATCH=${BATCH}x${GRAD_ACCUM}"
T0=$(date +%s)

# 1) theta_0: object-level responses -> fixed SFT dataset (+ untrained baseline eval)
python -m selfpred.generate --stage pre --out_dir "$OUT" --model "$MODEL" --cond "$COND" \
    --n_train "$N_TRAIN" --n_val "$N_VAL" --n_test "$N_TEST" $EXTRA_PRE

# 2) LoRA SFT (r=32, alpha=64, dropout=0.05, AdamW, bs=16, 1 epoch)
python -m selfpred.train --data_dir "$OUT" --model "$MODEL" --run_name "${MODEL_TAG}-word-${COND}" \
    --lr "$LR" --batch_size "$BATCH" --grad_accum "$GRAD_ACCUM" --max_steps "$MAX_STEPS"

# 3) theta_1: regenerate test responses with the adapter, predict all 15 (n,h) conditions
python -m selfpred.generate --stage post --out_dir "$OUT" --model "$MODEL" --cond "$COND" \
    --adapter "$OUT/adapter" --n_test "$N_TEST"

# 4) aggregate whatever runs exist so far (the later-finishing task produces the full report)
python -m selfpred.analyze --root "$ROOT"

echo "Total wall time: $(( ($(date +%s) - T0) / 60 )) min"
echo "End date : $(date)"
