#!/bin/bash
#SBATCH --job-name=o4m-exp-B
#SBATCH --partition=gpu
#SBATCH --account=bruce.maxwell
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/explorer/o4m_B_%j.out
#SBATCH --error=logs/explorer/o4m_B_%j.err

# Experiment B: Dexterity-adapted (r_LR + r_HD - 20*Δmax_x, support_min=0.85)
# Running on A100 (submit A on H200, B on A100, C on A100 for parallel runs).

set -euo pipefail
cd "$HOME/dexterity-challenge"

module purge
module load cuda/12.1.1
export PATH="$HOME/.local/bin:$PATH"
source .venv/bin/activate

if [[ -f .env ]]; then set -a; source .env; set +a; fi

mkdir -p logs/explorer checkpoints/o4m/exp_B

python -m src.run.train_o4m \
    --config configs/o4m_B.yaml \
    --no-wandb \
    --n-envs 16

echo "[o4m-B] done — checkpoints at checkpoints/o4m/exp_B/"
