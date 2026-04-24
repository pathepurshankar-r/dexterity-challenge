#!/bin/bash
#SBATCH --job-name=o4m-exp-C
#SBATCH --partition=gpu
#SBATCH --account=bruce.maxwell
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/explorer/o4m_C_%j.out
#SBATCH --error=logs/explorer/o4m_C_%j.err

# Experiment C: density-direct (β·r_HD - 20*Δmax_x + Δdensity, support_min=0.95)
# Novel arm — directly optimises the API density signal.

set -euo pipefail
cd "$HOME/dexterity-challenge"

module purge
module load cuda/12.1.1
export PATH="$HOME/.local/bin:$PATH"
source .venv/bin/activate

if [[ -f .env ]]; then set -a; source .env; set +a; fi

mkdir -p logs/explorer checkpoints/o4m/exp_C

python -m src.run.train_o4m \
    --config configs/o4m_C.yaml \
    --no-wandb \
    --n-envs 16

echo "[o4m-C] done — checkpoints at checkpoints/o4m/exp_C/"
