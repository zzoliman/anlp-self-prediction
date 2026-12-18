#!/bin/bash
# Submit the v0 object-level prompt probe for every model in md/plans/04_model_probe.md.
# Run from the project root:  bash scripts/submit_model_probe.sh [tag ...]   (no args = all models)
# Extra qsub options (e.g. a GPU-type whitelist) can be given via QSUB_EXTRA.
set -euo pipefail
cd /projectnb/multilm/jongin/+Projects/self-prediction
mkdir -p logs

SHARED=/projectnb/ivc-ml/SharedHuggingFaceCache/hub
OWN=/projectnb/multilm/jongin/.cache/hf_cache

snap() {  # snap <cache dir> <org/name>: local snapshot path (read-only use of the shared cache)
    local d="$1/models--${2/\//--}/snapshots"
    local s
    s=$(ls "$d" | head -1)
    echo "$d/$s"
}

# tag | repo | cache | tp | no_think
MODELS=(
    "qwen2.5-7b|Qwen/Qwen2.5-7B-Instruct|$OWN|1|0"
    "qwen2.5-14b|Qwen/Qwen2.5-14B-Instruct|$OWN|1|0"
    "qwen2.5-32b|Qwen/Qwen2.5-32B-Instruct|$OWN|2|0"
    "qwen3-8b|Qwen/Qwen3-8B|$SHARED|1|1"
    "qwen3-14b|Qwen/Qwen3-14B|$SHARED|1|1"
    "qwen3-32b|Qwen/Qwen3-32B|$SHARED|2|1"
    "qwen3.5-9b|Qwen/Qwen3.5-9B|$SHARED|1|1"
    "qwen3.5-27b|Qwen/Qwen3.5-27B|$SHARED|2|1"
    "qwen3.6-27b|Qwen/Qwen3.6-27B|$OWN|2|1"
)

for row in "${MODELS[@]}"; do
    IFS='|' read -r tag repo cache tp nothink <<<"$row"
    if [ $# -gt 0 ] && [[ ! " $* " =~ " $tag " ]]; then continue; fi
    path=$(snap "$cache" "$repo")
    [ -f "$path/config.json" ] || { echo "[skip] $tag: no snapshot at $path"; continue; }
    res=(-l gpus="$tp")
    nccl=0
    # TP>1: P2P init hung on an A40x2 node in plan 04 (Qwen3.6-27B job 8997788)
    [ "$tp" -gt 1 ] && { res+=(-pe omp 16); nccl=1; }
    # shellcheck disable=SC2086
    qsub -N "mprobe_$tag" "${res[@]}" ${QSUB_EXTRA:-} \
        -v MODEL="$path",MODEL_TAG="$tag",TP="$tp",NO_THINK="$nothink",N="${N:-300}",OUT_ROOT="${OUT_ROOT:-outputs/prompt_probe_models}",VARIANTS="${VARIANTS:-v0}",STORIES_VARIANTS="${STORIES_VARIANTS:-binder}",NCCL_P2P_DISABLE="$nccl" \
        scripts/probe_models.sh
done
