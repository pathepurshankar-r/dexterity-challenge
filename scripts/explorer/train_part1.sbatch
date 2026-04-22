#!/bin/bash
#SBATCH --job-name=dexterity-ppo-fresh
#SBATCH --partition=gpu
#SBATCH --account=bruce.maxwell
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/explorer/ppo_fresh_%j.out
#SBATCH --error=logs/explorer/ppo_fresh_%j.err

# Fresh-from-scratch training with the stability-aware action mask
# (rl_cluster.yaml has mask_enforces_stability: true). Not resuming from
# the 4M ckpt because that policy trained WITHOUT the stability signal
# and its "optimal" actions are now mask-rejected — resuming would make
# PPO climb out of a bad basin rather than starting in a clean one.
#
# Target: 15M steps in 8h on H200 (3x A100 throughput observed at
# fps=223; H200 typically hits 500-700). If H200 queue is long, override
# with `sbatch --gres=gpu:a100:1`.

set -euo pipefail
cd "$HOME/dexterity-challenge"

module purge
module load cuda/12.1.1
export PATH="$HOME/.local/bin:$PATH"
source .venv/bin/activate

if [[ -f .env ]]; then set -a; source .env; set +a; fi
# Compute nodes can't reach api.wandb.ai (wandb.init hangs even with
# mode=offline). Keep W&B fully off inline; tb events get replayed to
# wandb.ai by scripts/explorer/wandb_bridge.sbatch running on `short`.

mkdir -p logs/explorer "checkpoints/ppo/${SLURM_JOB_ID:-local}"

python -m src.rl.gopt_adapter.train \
    --config configs/rl_cluster.yaml \
    --total-steps 15000000 \
    --num-envs 16 \
    --seq-len 300 \
    --checkpoint-dir "checkpoints/ppo/${SLURM_JOB_ID:-local}" \
    --checkpoint-every 2000000 \
    --no-wandb \
    --run-name "cluster-fresh-${SLURM_JOB_ID:-local}"

echo "[train] done — final checkpoint at checkpoints/ppo/${SLURM_JOB_ID:-local}/ppo_final_*.zip"
