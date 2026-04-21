#!/bin/bash
#SBATCH --job-name=dexterity-ppo-ft
#SBATCH --partition=gpu
#SBATCH --account=bruce.maxwell
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/explorer/ppo_ft_%j.out
#SBATCH --error=logs/explorer/ppo_ft_%j.err

# Phase 8 fine-tune: optional 20M more from the best main-run checkpoint,
# with lr 1e-5 flat (no decay). Run only if the 40M main hits IQM < 0.55.
set -euo pipefail
cd "$HOME/dexterity-challenge"

module purge
module load anaconda3/2024.06
module load cuda/12.1.1

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate dexterity-gopt

if [[ -f .env ]]; then
    set -a; source .env; set +a
fi
export WANDB_PROJECT="${WANDB_PROJECT:-dexterity-gopt}"
export WANDB_MODE="${WANDB_MODE:-online}"

python -m src.rl.gopt_adapter.train \
    --config configs/rl_cluster.yaml \
    --total-steps 20000000 \
    --num-envs 16 \
    --seq-len 300 \
    --warmstart checkpoints/ppo/ppo_final_40000000.zip \
    --checkpoint-dir checkpoints/ppo \
    --run-name "cluster-ft-${SLURM_JOB_ID:-local}"
