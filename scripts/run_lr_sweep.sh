#!/bin/bash -l
#$ -P multilm
#$ -N selfpred_lr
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

# LR sweep for the prefix-conditioned (mixed) SFT run: is h>=3 at majority level because of undertraining?
# Reuses the theta_0 SFT data of the base run (greedy -> identical), so only train + post-eval run here.
# Untrained / prefix-free baselines are linked from the base run so analyze.py produces the full report.
#
# Submit from the project root:  qsub scripts/run_lr_sweep.sh
# Other LRs:                      qsub -v LRS="5e-5+3e-4" -t 1-2 scripts/run_lr_sweep.sh   ("+"-separated)

echo "Start date : $(date)  Job ID : $JOB_ID  $SGE_TASK_ID"
nvidia-smi -L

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

MODEL=${MODEL:-Qwen/Qwen2.5-7B-Instruct}
MODEL_TAG=${MODEL_TAG:-qwen2.5-7b}
N_TEST=${N_TEST:-500}
BATCH=${BATCH:-8}
GRAD_ACCUM=${GRAD_ACCUM:-2}
LRS=${LRS:-1e-4+2e-4}
BASE=${BASE:-outputs/$MODEL_TAG/word}

IFS='+' read -ra LR_LIST <<< "$LRS"
LR=${LR_LIST[$(( ${SGE_TASK_ID:-1} - 1 ))]}

ROOT=outputs/$MODEL_TAG/lr_sweep/lr$LR
OUT=$ROOT/mixed
mkdir -p "$OUT"
rm -f "$OUT/timings.json"
# theta_0 data + untrained baseline from the base run
for f in train.jsonl val.jsonl object_train_theta0.jsonl object_val_theta0.jsonl \
         object_test_wiki_untrained.jsonl object_test_stories_untrained.jsonl \
         preds_untrained_wiki.jsonl preds_untrained_stories.jsonl; do
    cp "$BASE/mixed/$f" "$OUT/"
done
python - "$BASE/mixed/retention.json" "$OUT/retention.json" <<'EOF'
import json, sys
r = json.load(open(sys.argv[1]))
json.dump({k: v for k, v in r.items() if not k.endswith("/mixed")}, open(sys.argv[2], "w"), indent=2)
EOF
ln -sfn "$(realpath "$BASE/prefix_free")" "$ROOT/prefix_free"
echo "LR=$LR  OUT=$OUT  BATCH=${BATCH}x${GRAD_ACCUM}"
T0=$(date +%s)

python -m selfpred.train --data_dir "$OUT" --model "$MODEL" --run_name "${MODEL_TAG}-word-mixed-lr$LR" \
    --lr "$LR" --batch_size "$BATCH" --grad_accum "$GRAD_ACCUM"

python -m selfpred.generate --stage post --out_dir "$OUT" --model "$MODEL" --cond mixed \
    --adapter "$OUT/adapter" --n_test "$N_TEST"

python -m selfpred.analyze --root "$ROOT"

echo "Total wall time: $(( ($(date +%s) - T0) / 60 )) min"
echo "End date : $(date)"
