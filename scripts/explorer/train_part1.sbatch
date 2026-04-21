#!/bin/bash
#SBATCH --job-name=dexterity-ppo-p1
#SBATCH --partition=gpu                   # TODO: confirm Explorer's actual GPU partition name
#SBATCH --gres=gpu:a100:1                 # fallback: gpu:v100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=logs/explorer/ppo_p1_%j.out
#SBATCH --error=logs/explorer/ppo_p1_%j.err

set -euo pipefail
cd "$HOME/dexterity-challenge"

# --- modules (confirm versions with `module avail` on first login) ---
module load anaconda3/2024.06 || module load anaconda3
module load cuda/12.1 || true

# --- env ---
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate dexterity-gopt

# --- W&B credentials (set WANDB_API_KEY in .env or export before sbatch) ---
if [[ -f .env ]]; then
    set -a; source .env; set +a
fi
export WANDB_PROJECT="${WANDB_PROJECT:-dexterity-gopt}"
export WANDB_MODE="${WANDB_MODE:-online}"

mkdir -p logs/explorer checkpoints/ppo

# --- train part 1: 0 → 20M steps ---
python -m src.rl.gopt_adapter.train \
    --config configs/rl_cluster.yaml \
    --total-steps 20000000 \
    --num-envs 16 \
    --seq-len 300 \
    --warmstart checkpoints/bc_warmstart.pt \
    --checkpoint-dir checkpoints/ppo \
    --run-name "cluster-p1-${SLURM_JOB_ID:-local}"

echo "[p1] done — checkpoint at checkpoints/ppo/ppo_final_20000000.zip"
