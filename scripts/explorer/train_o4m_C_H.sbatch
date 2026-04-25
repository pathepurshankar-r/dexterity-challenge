#!/bin/bash
#SBATCH --job-name=o4m-exp-C-H
#SBATCH --partition=gpu
#SBATCH --account=bruce.maxwell
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/explorer/o4m_C_H_%j.out
#SBATCH --error=logs/explorer/o4m_C_H_%j.err

# Experiment C-H: density-direct on H200 (higher steps target)

set -euo pipefail
cd "$HOME/dexterity-challenge"

module purge
module load cuda/12.1.1
export PATH="$HOME/.local/bin:$PATH"
source .venv/bin/activate

if [[ -f .env ]]; then set -a; source .env; set +a; fi

mkdir -p logs/explorer checkpoints/o4m/exp_C_H

python -u -m src.run.train_o4m \
    --config configs/o4m_C_H.yaml \
    --no-wandb \
    --n-envs 16

echo "[o4m-C-H] done — checkpoints at checkpoints/o4m/exp_C_H/"
