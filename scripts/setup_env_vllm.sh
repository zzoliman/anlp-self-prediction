#!/bin/bash -l
# One-time setup for the model-comparison probe (md/plans/04_model_probe.md):
# a separate env with a recent vLLM (Qwen3.5 / Qwen3.6 = qwen3_5 architecture needs it).
# The training pipeline keeps using the pinned `self-prediction` env (vLLM 0.10.1.1).
# Run on a login node:  bash scripts/setup_env_vllm.sh [--no-download]
set -euo pipefail

ENV=/projectnb/multilm/jongin/anaconda3/envs/self-prediction-vllm

module load miniconda/23.11.0
if [ ! -d "$ENV" ]; then
    conda create -y -p "$ENV" python=3.12
fi
conda activate "$ENV"
export PYTHONNOUSERSITE=1

pip install --upgrade pip
pip install vllm pandas
python -c "import vllm, transformers, torch; print('vllm', vllm.__version__, '| transformers', transformers.__version__, '| torch', torch.__version__, '| cuda', torch.version.cuda)"

if [ "${1:-}" != "--no-download" ]; then
    # Models not in the shared cache go to our own cache (HUGGINGFACE_HUB_CACHE from ~/.bashrc)
    export HUGGINGFACE_HUB_CACHE=/projectnb/multilm/jongin/.cache/hf_cache
    for m in Qwen/Qwen2.5-14B-Instruct Qwen/Qwen2.5-32B-Instruct Qwen/Qwen3.6-27B; do
        python -c "import sys; from huggingface_hub import snapshot_download; print(snapshot_download(sys.argv[1]))" "$m"
    done
fi
