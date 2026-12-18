#!/bin/bash
# Submit the Qwen3 main experiment (md/plans/07_main_sft.md). Run from anywhere:
#   bash scripts/submit_main.sh [tag ...]        (no args = all four models)
# FIXED_LR=2e-5 bash scripts/submit_main.sh : no LR sweep. One train+test job per model x cond
#   (STAGE=train_test, model order 4b, 8b, 14b, 32b; mixed then prefix_free), then the untrained jobs.
# Default (LR sweep) submission order:
#   1. sweep jobs, LR-major: for LR in 2e-5, 5e-5, 1e-5 -> for model 4b, 8b, 14b, 32b -> mixed, prefix_free
#   2. untrained jobs (one per model)
#   3. test jobs (one per model x cond, held on that model x cond's three sweep jobs)
# A job is skipped if a job with the same name is already queued/running or its final output exists,
# so the script can be re-run safely. prep (CPU, here) is skipped if sft_data/retained.json exists.
# Smoke test (qwen3-4b, 5 steps, 16 val/test prompts, outputs/main_smoke):
#   SMOKE=1 bash scripts/submit_main.sh qwen3-4b
set -euo pipefail
cd /projectnb/multilm/jongin/+Projects/self-prediction
mkdir -p logs

PY="env PYTHONNOUSERSITE=1 /projectnb/multilm/jongin/anaconda3/envs/self-prediction-vllm/bin/python"
SHARED=/projectnb/ivc-ml/SharedHuggingFaceCache/hub
LRS=(2e-5 5e-5 1e-5)  # submission order
CONDS=(mixed prefix_free)

# tag | repo | snapshot revision (pinned: same as the theta_0 responses in outputs/main/<tag>/meta.json)
MODELS=(
    "qwen3-4b|Qwen/Qwen3-4B|1cfa9a7208912126459214e8b04321603b3df60c"
    "qwen3-8b|Qwen/Qwen3-8B|b968826d9c46dd6066d109eabc6255188de91218"
    "qwen3-14b|Qwen/Qwen3-14B|40c069824f4251a91eefaf281ebe4c544efd3e18"
    "qwen3-32b|Qwen/Qwen3-32B|9216db5781bf21249d130ec9da846c4624c16137"
)

if [ "${SMOKE:-0}" = "1" ]; then
    ROOT=outputs/main_smoke; EXTRA="MAX_STEPS=5,N_VAL=16,N_TEST=16"; PREP_SIZES="--n_test 16"; P=smk
else
    ROOT=outputs/main; EXTRA="MAX_STEPS=-1,N_VAL=200,N_TEST=500"; PREP_SIZES=""; P=main
fi
EXTRA="$EXTRA,BATCH=${BATCH:-16},GRAD_ACCUM=${GRAD_ACCUM:-2}"  # micro-batch override (effective batch = BATCH x GRAD_ACCUM)

# job names currently queued or running (full names, qstat -r prints them untruncated)
QUEUED=$(qstat -u "$USER" -r 2>/dev/null | awk '/Full jobname:/ {print $3}')
queued() { grep -qx "$1" <<<"$QUEUED"; }
job_id() { qstat -u "$USER" -r 2>/dev/null | awk -v n="$1" '/^ *[0-9]+ / {id=$1} /Full jobname:/ && $3==n {print id}'; }

declare -A PATHS
TAGS=()
for row in "${MODELS[@]}"; do
    IFS='|' read -r tag repo rev <<<"$row"
    if [ $# -gt 0 ] && [[ ! " $* " =~ " $tag " ]]; then continue; fi
    path="$SHARED/models--${repo/\//--}/snapshots/$rev"
    [ -f "$path/config.json" ] || { echo "[skip] $tag: no snapshot at $path"; continue; }
    PATHS[$tag]=$path
    TAGS+=("$tag")
    if [ -f "$ROOT/$tag/sft_data/retained.json" ]; then
        echo "[prep] $tag: sft_data exists, kept"
    else
        # shellcheck disable=SC2086
        $PY -m selfpred.main_exp prep --tag "$tag" --root "$ROOT" $PREP_SIZES
    fi
done

submit() {  # submit <name> <final output file> <qsub args...>; prints the job id (new or already queued)
    local name=$1 done_file=$2
    shift 2
    if [ -e "$done_file" ]; then echo "[skip] $name: $done_file exists" >&2; return; fi
    if queued "$name"; then echo "[skip] $name: already queued" >&2; job_id "$name"; return; fi
    local id
    id=$(qsub -terse -N "$name" "$@")
    echo "[submit] $name -> $id" >&2
    echo "$id"
}

if [ -n "${FIXED_LR:-}" ]; then
    # no LR sweep: one train+test job per model x cond (model order 4b, 8b, 14b, 32b), then the untrained jobs
    for tag in "${TAGS[@]}"; do
        for cond in "${CONDS[@]}"; do
            submit "${P}_tt_${tag}_${cond}_$FIXED_LR" "$ROOT/$tag/sft/$cond/test/meta.json" \
                -v "STAGE=train_test,COND=$cond,LR=$FIXED_LR,TAG=$tag,MODEL=${PATHS[$tag]},ROOT=$ROOT,$EXTRA" scripts/main_job.sh >/dev/null
        done
    done
    for tag in "${TAGS[@]}"; do
        submit "${P}_untr_$tag" "$ROOT/$tag/untrained/meta.json" \
            -v "STAGE=untrained,TAG=$tag,MODEL=${PATHS[$tag]},ROOT=$ROOT,$EXTRA" scripts/main_job.sh >/dev/null
    done
    exit 0
fi
EXTRA="$EXTRA,BATCH=${BATCH:-16},GRAD_ACCUM=${GRAD_ACCUM:-2}"  # micro-batch override (effective batch = BATCH x GRAD_ACCUM)

declare -A SWEEP_IDS
for lr in "${LRS[@]}"; do
    for tag in "${TAGS[@]}"; do
        for cond in "${CONDS[@]}"; do
            V="TAG=$tag,MODEL=${PATHS[$tag]},ROOT=$ROOT,$EXTRA"
            id=$(submit "${P}_sw_${tag}_${cond}_$lr" "$ROOT/$tag/sft/$cond/lr$lr/val_metrics.json" \
                -v "STAGE=sweep,COND=$cond,LR=$lr,$V" scripts/main_job.sh)
            [ -n "$id" ] && SWEEP_IDS[$tag,$cond]="${SWEEP_IDS[$tag,$cond]:+${SWEEP_IDS[$tag,$cond]},}$id"
        done
    done
done

for tag in "${TAGS[@]}"; do
    submit "${P}_untr_$tag" "$ROOT/$tag/untrained/meta.json" \
        -v "STAGE=untrained,TAG=$tag,MODEL=${PATHS[$tag]},ROOT=$ROOT,$EXTRA" scripts/main_job.sh >/dev/null
done

for tag in "${TAGS[@]}"; do
    for cond in "${CONDS[@]}"; do
        hold=()
        [ -n "${SWEEP_IDS[$tag,$cond]:-}" ] && hold=(-hold_jid "${SWEEP_IDS[$tag,$cond]}")
        submit "${P}_test_${tag}_$cond" "$ROOT/$tag/sft/$cond/test/meta.json" "${hold[@]}" \
            -v "STAGE=test,COND=$cond,TAG=$tag,MODEL=${PATHS[$tag]},ROOT=$ROOT,$EXTRA" scripts/main_job.sh >/dev/null
    done
done
