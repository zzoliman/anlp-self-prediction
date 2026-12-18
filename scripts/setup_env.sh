#!/bin/bash -l
# One-time setup: conda env + packages + model pre-download.
# Run on a login node:  bash scripts/setup_env.sh
set -euo pipefail

ENV=/projectnb/multilm/jongin/anaconda3/envs/self-prediction
MODEL=${MODEL:-Qwen/Qwen2.5-7B-Instruct}

module load miniconda/23.11.0
if [ ! -d "$ENV" ]; then
    conda create -y -p "$ENV" python=3.11
fi
conda activate "$ENV"
export PYTHONNOUSERSITE=1

# vLLM 0.10.1.1 pulls torch 2.7.1 (+cu126)
pip install "vllm==0.10.1.1"
# vllm 0.10.1.1 breaks with transformers 5.x (HybridCache removed); pin a 4.55 release
pip install "transformers==4.55.4"
pip install "peft==0.17.0" "transformers==4.55.4" pandas matplotlib wandb

export HF_HOME=/projectnb/ivc-ml/SharedHuggingFaceCache
# Pre-download so the two SGE array tasks don't race on the shared cache
# (huggingface_hub>=1.0 dropped `huggingface-cli`; use the Python API to avoid PATH shadowing)
python -c "import sys; from huggingface_hub import snapshot_download; print(snapshot_download(sys.argv[1]))" "$MODEL"

python -c "import vllm, peft, transformers, torch; print('vllm', vllm.__version__, '| peft', peft.__version__, '| transformers', transformers.__version__, '| torch', torch.__version__)"
cd "$(dirname "$0")/.." && python -m selfpred.common --selftest
