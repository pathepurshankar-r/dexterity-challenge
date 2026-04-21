#!/bin/bash
#SBATCH --job-name=dexterity-smoke
#SBATCH --partition=gpu-short
#SBATCH --account=bruce.maxwell
#SBATCH --gres=gpu:v100-sxm2:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/explorer/smoke_%j.out
#SBATCH --error=logs/explorer/smoke_%j.err

# 5k-step GPU smoke: validates the .venv works on a compute node, GPU is
# detected, and one rollout+update cycle completes. Finishes in < 5 min
# of compute (queue wait dominates).

set -euo pipefail
cd "$HOME/dexterity-challenge"

module purge
module load cuda/12.1.1

export PATH="$HOME/.local/bin:$PATH"
source .venv/bin/activate

mkdir -p logs/explorer checkpoints/ppo

python -c "import torch; print('cuda available:', torch.cuda.is_available()); print('device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"

python -m src.rl.gopt_adapter.train \
    --total-steps 5000 \
    --num-envs 4 \
    --seq-len 120 \
    --warmstart checkpoints/bc_warmstart.pt \
    --checkpoint-dir checkpoints/ppo_smoke \
    --no-wandb

echo "[smoke] done"
