#!/bin/bash
# Submit main-experiment object-level generation, one H200 job per model (md/plans/06_main_object_gen.md).
# Run from the project root:  bash scripts/submit_gen_object.sh [tag ...]   (no args = all models)
# Smoke test:  LIMIT=64 OUT_ROOT=outputs/main_smoke bash scripts/submit_gen_object.sh qwen3-32b
set -euo pipefail
cd /projectnb/multilm/jongin/+Projects/self-prediction
mkdir -p logs

SHARED=/projectnb/ivc-ml/SharedHuggingFaceCache/hub

snap() {  # snap <cache dir> <org/name>: local snapshot path (read-only use of the shared cache)
    local d="$1/models--${2/\//--}/snapshots"
    local s
    s=$(ls "$d" | head -1)
    echo "$d/$s"
}

# tag | repo | cache   (Qwen3 hybrid models, thinking disabled via the chat template)
MODELS=(
    "qwen3-4b|Qwen/Qwen3-4B|$SHARED"
    "qwen3-8b|Qwen/Qwen3-8B|$SHARED"
    "qwen3-14b|Qwen/Qwen3-14B|$SHARED"
    "qwen3-32b|Qwen/Qwen3-32B|$SHARED"
)

for row in "${MODELS[@]}"; do
    IFS='|' read -r tag repo cache <<<"$row"
    if [ $# -gt 0 ] && [[ ! " $* " =~ " $tag " ]]; then continue; fi
    path=$(snap "$cache" "$repo")
    [ -f "$path/config.json" ] || { echo "[skip] $tag: no snapshot at $path"; continue; }
    qsub -N "gen_$tag" \
        -v MODEL="$path",MODEL_TAG="$tag",OUT_ROOT="${OUT_ROOT:-outputs/main}",BS="${BS:-32}",MAX_NEW="${MAX_NEW:-128}",LIMIT="${LIMIT:-}" \
        scripts/gen_object.sh
done
