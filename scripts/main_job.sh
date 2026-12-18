#!/bin/bash -l
#$ -P multilm
#$ -N selfpred_main
#$ -pe omp 8
#$ -l gpus=1
#$ -l gpu_type=H200
#$ -l h_rt=08:00:00
#$ -o logs
#$ -j y

# Qwen3 main experiment (md/plans/07_main_sft.md), one stage per job. Submit everything with
#   bash scripts/submit_main.sh [tag ...]
# STAGE=sweep     : LoRA SFT (COND, LR) + wiki-val evaluation of that adapter
# STAGE=test      : select the best LR of COND on val, evaluate on test_wiki / test_stories
# STAGE=train_test: fixed LR (no sweep): LoRA SFT (COND, LR) + test evaluation of that adapter
# STAGE=untrained : theta_0 baselines (pc and pf_eval formats) on the theta_0 test responses

echo "Start date : $(date)  Job ID : $JOB_ID  host: $(hostname)  STAGE=$STAGE TAG=$TAG COND=${COND:-} LR=${LR:-}"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

module load miniconda/23.11.0
conda activate /projectnb/multilm/jongin/anaconda3/envs/self-prediction-vllm

export HUGGINGFACE_HUB_CACHE=/projectnb/multilm/jongin/.cache/hf_cache
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1

set -euo pipefail
cd /projectnb/multilm/jongin/+Projects/self-prediction

: "${STAGE:?}" "${TAG:?}" "${MODEL:?}"
ROOT=${ROOT:-outputs/main}
SIZES=(--n_val "${N_VAL:-200}" --n_test "${N_TEST:-500}")

case "$STAGE" in
    sweep)
        : "${COND:?}" "${LR:?}"
        OUT=$ROOT/$TAG/sft/$COND/lr$LR
        python -m selfpred.train --data_dir "$ROOT/$TAG/sft_data/$COND" --out_dir "$OUT" --model "$MODEL" \
            --run_name "$TAG-$COND-lr$LR" --no_think --report_to none \
            --lr "$LR" --batch_size "${BATCH:-16}" --grad_accum "${GRAD_ACCUM:-2}" --max_steps "${MAX_STEPS:--1}"
        python -m selfpred.main_exp eval_val --tag "$TAG" --model "$MODEL" --root "$ROOT" --cond "$COND" --lr "$LR" "${SIZES[@]}"
        ;;
    train_test)
        # fixed LR, no sweep: train, then evaluate on test_wiki / test_stories with this adapter
        : "${COND:?}" "${LR:?}"
        OUT=$ROOT/$TAG/sft/$COND/lr$LR
        python -m selfpred.train --data_dir "$ROOT/$TAG/sft_data/$COND" --out_dir "$OUT" --model "$MODEL" \
            --run_name "$TAG-$COND-lr$LR" --no_think --report_to none \
            --lr "$LR" --batch_size "${BATCH:-16}" --grad_accum "${GRAD_ACCUM:-2}" --max_steps "${MAX_STEPS:--1}"
        python -m selfpred.main_exp test --tag "$TAG" --model "$MODEL" --root "$ROOT" --cond "$COND" --fixed_lr "$LR" "${SIZES[@]}"
        ;;
    test)
        : "${COND:?}"
        python -m selfpred.main_exp test --tag "$TAG" --model "$MODEL" --root "$ROOT" --cond "$COND" "${SIZES[@]}"
        ;;
    untrained)
        python -m selfpred.main_exp untrained --tag "$TAG" --model "$MODEL" --root "$ROOT" "${SIZES[@]}"
        ;;
    *) echo "unknown STAGE $STAGE"; exit 1 ;;
esac
echo "End date : $(date)"
