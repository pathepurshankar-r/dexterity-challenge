#!/bin/bash
#SBATCH --job-name=o4m-exp-A
#SBATCH --partition=gpu
#SBATCH --account=bruce.maxwell
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/explorer/o4m_A_%j.out
#SBATCH --error=logs/explorer/o4m_A_%j.err

# Experiment A: paper-pure O4M-SP reward (r_LR + r_HD, support_min=0.66)
# Override with --gres=gpu:a100:1 if H200 queue is long.
# No W&B on compute nodes — TensorBoard events at checkpoints/o4m/exp_A/tb/

set -euo pipefail
cd "$HOME/dexterity-challenge"

module purge
module load cuda/12.1.1
export PATH="$HOME/.local/bin:$PATH"
source .venv/bin/activate

if [[ -f .env ]]; then set -a; source .env; set +a; fi

mkdir -p logs/explorer checkpoints/o4m/exp_A

python -m src.run.train_o4m \
    --config configs/o4m_A.yaml \
    --no-wandb \
    --n-envs 16

echo "[o4m-A] done — checkpoints at checkpoints/o4m/exp_A/"
