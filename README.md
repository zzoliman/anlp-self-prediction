# Self-Prediction from Partial Generations

Code for *Self-Prediction from Partial Generations*. We fine-tune language models to predict a word later in their own response after being shown the first $n$ words of that response (prefix-conditioned hypothetical self-prediction). The approach extends [Binder et al. (2025)](https://github.com/felixbinder/introspection_self_prediction).

Experiments use Qwen3-4B, 8B, and 14B, prefix lengths $n \in \{0,2,4,6,8\}$, and horizons $h \in \{1,3,5\}$. Each model is trained on Wikipedia continuation prompts and evaluated on held-out Wikipedia prompts and on story prompts (out of domain).

## Repository layout

| Path | Contents |
|---|---|
| `selfpred/` | Data construction, object-level generation, LoRA SFT, evaluation, and analysis |
| `scripts/` | Environment setup and SGE job-submission scripts |
| `notebooks/` | Result analysis and figures (`notebooks/qwen3_results.ipynb`) |

## Setup

1. Clone the Binder et al. repository into the project root. Its datasets are used as the source of the Wikipedia and story prompts:
   ```bash
   git clone https://github.com/felixbinder/introspection_self_prediction.git
   ```
2. Create the environment (conda; torch 2.14, transformers 5.22, peft 0.22):
   ```bash
   bash scripts/setup_env_vllm.sh
   ```

The scripts were written for an SGE cluster with H200 GPUs (Boston University SCC). Absolute paths, environment locations, and the Hugging Face cache directory in `scripts/` need to be adapted to other machines.

## Running the main experiment

```bash
# 1. Object-level responses of the original models (theta_0) on all prompt pools
bash scripts/submit_gen_object.sh qwen3-4b qwen3-8b qwen3-14b

# 2. Build SFT data, train prefix-conditioned and prefix-free LoRA adapters (lr 2e-5),
#    regenerate test responses with each adapter, and evaluate; also runs the untrained baselines
FIXED_LR=2e-5 bash scripts/submit_main.sh qwen3-4b qwen3-8b qwen3-14b

# 3. Aggregate results (accuracy per (n, h), majority baselines, bootstrap CIs)
python -m selfpred.analyze_main --root outputs/main --tags qwen3-4b,qwen3-8b,qwen3-14b
```

Outputs are written to `outputs/main/<model>/`.
