#!/bin/bash
#SBATCH --job-name=dexterity-ppo-p2
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=logs/explorer/ppo_p2_%j.out
#SBATCH --error=logs/explorer/ppo_p2_%j.err

set -euo pipefail
cd "$HOME/dexterity-challenge"

module load anaconda3/2024.06 || module load anaconda3
module load cuda/12.1 || true
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate dexterity-gopt

if [[ -f .env ]]; then
    set -a; source .env; set +a
fi
export WANDB_PROJECT="${WANDB_PROJECT:-dexterity-gopt}"
export WANDB_MODE="${WANDB_MODE:-online}"

# --- train part 2: 20M → 40M, warm-started from part 1's final ckpt ---
python -m src.rl.gopt_adapter.train \
    --config configs/rl_cluster.yaml \
    --total-steps 20000000 \
    --num-envs 16 \
    --seq-len 300 \
    --warmstart checkpoints/ppo/ppo_final_20000000.zip \
    --checkpoint-dir checkpoints/ppo \
    --run-name "cluster-p2-${SLURM_JOB_ID:-local}"

echo "[p2] done — final at checkpoints/ppo/ppo_final_20000000.zip"
