#!/bin/bash
#SBATCH --job-name=dexterity-ppo
#SBATCH --partition=gpu
#SBATCH --account=bruce.maxwell
#SBATCH --gres=gpu:h200:1                 # try H200 first; see fallback instructions below
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=08:00:00                   # gpu partition max
#SBATCH --output=logs/explorer/ppo_%j.out
#SBATCH --error=logs/explorer/ppo_%j.err

# If H200 unavailable/queued too long, resubmit with one of:
#     sed -i 's/gpu:h200:1/gpu:a100:1/' scripts/explorer/train_part1.sbatch
#     sed -i 's/gpu:h200:1/gpu:v100-sxm2:1/' scripts/explorer/train_part1.sbatch

set -euo pipefail
cd "$HOME/dexterity-challenge"

module purge
module load cuda/12.1.1

# uv venv created on Explorer (login node's conda solver OOMs on heavy
# torch/cuda deps — uv+pip is lighter and gives the same result).
export PATH="$HOME/.local/bin:$PATH"
source .venv/bin/activate

# W&B credentials — .env is sourced if present (gitignored). Default to
# offline mode so the job never blocks on network; run `wandb sync` from
# a login node after the job finishes to push metrics to wandb.ai.
if [[ -f .env ]]; then
    set -a; source .env; set +a
fi
export WANDB_PROJECT="${WANDB_PROJECT:-dexterity-gopt}"
export WANDB_MODE="${WANDB_MODE:-offline}"

mkdir -p logs/explorer checkpoints/ppo

# Single-shot 40M run — fits well inside the 8h partition wall on A100 or H200
# (expected 2-4h of actual compute; budget 6h worst case, leaves 2h safety).
python -m src.rl.gopt_adapter.train \
    --config configs/rl_cluster.yaml \
    --total-steps 40000000 \
    --num-envs 16 \
    --seq-len 300 \
    --checkpoint-dir "checkpoints/ppo/${SLURM_JOB_ID:-local}" \
    --checkpoint-every 2000000 \
    --run-name "cluster-${SLURM_JOB_ID:-local}"
# BC warmstart skipped — sb3 MultiInputPolicy feature extractor has a
# different layout than our BCPolicy; training from scratch is fine at
# 40M steps (adds ~5M compared to warmstarted but well inside the
# compute budget).

echo "[train] done — final checkpoint at checkpoints/ppo/ppo_final_40000000.zip"
