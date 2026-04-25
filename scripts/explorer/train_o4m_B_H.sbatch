#!/bin/bash
#SBATCH --job-name=o4m-exp-B-H
#SBATCH --partition=gpu
#SBATCH --account=bruce.maxwell
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/explorer/o4m_B_H_%j.out
#SBATCH --error=logs/explorer/o4m_B_H_%j.err

# Experiment B-H: Dexterity-adapted on H200 (higher steps target)

set -euo pipefail
cd "$HOME/dexterity-challenge"

module purge
module load cuda/12.1.1
export PATH="$HOME/.local/bin:$PATH"
source .venv/bin/activate

if [[ -f .env ]]; then set -a; source .env; set +a; fi

mkdir -p logs/explorer checkpoints/o4m/exp_B_H

python -u -m src.run.train_o4m \
    --config configs/o4m_B_H.yaml \
    --no-wandb \
    --n-envs 16

echo "[o4m-B-H] done — checkpoints at checkpoints/o4m/exp_B_H/"
