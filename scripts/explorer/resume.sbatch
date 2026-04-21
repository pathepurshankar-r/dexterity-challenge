#!/bin/bash
#SBATCH --job-name=dexterity-ppo-resume
#SBATCH --partition=gpu
#SBATCH --account=bruce.maxwell
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/explorer/ppo_resume_%j.out
#SBATCH --error=logs/explorer/ppo_resume_%j.err

# Resume from the latest checkpoint of a previous training job. Picks the
# highest-step ppo_ckpt_*_steps.zip across ALL checkpoints/ppo/*/ dirs so
# you don't have to specify a path.
#
# The RESUME_STEPS env var controls how many MORE env steps to run
# (defaults to 20M — tune based on how much wall time remains).
#   sbatch --export=ALL,RESUME_STEPS=15000000 scripts/explorer/resume.sbatch

set -euo pipefail
cd "$HOME/dexterity-challenge"

module purge
module load cuda/12.1.1
export PATH="$HOME/.local/bin:$PATH"
source .venv/bin/activate

if [[ -f .env ]]; then set -a; source .env; set +a; fi
export WANDB_PROJECT="${WANDB_PROJECT:-dexterity-gopt}"
export WANDB_MODE="${WANDB_MODE:-offline}"

# Find the latest checkpoint anywhere under checkpoints/ppo/
LATEST=$(ls -t checkpoints/ppo/*/ppo_ckpt_*_steps.zip 2>/dev/null | head -1)
if [[ -z "$LATEST" ]]; then
    echo "[resume] no checkpoint found under checkpoints/ppo/*/ppo_ckpt_*_steps.zip — aborting"
    exit 1
fi
STEPS="${RESUME_STEPS:-20000000}"

echo "[resume] latest checkpoint: $LATEST"
echo "[resume] will run another $STEPS steps"

mkdir -p logs/explorer "checkpoints/ppo/${SLURM_JOB_ID:-local}"

python -m src.rl.gopt_adapter.train \
    --config configs/rl_cluster.yaml \
    --resume "$LATEST" \
    --total-steps "$STEPS" \
    --num-envs 16 \
    --seq-len 300 \
    --checkpoint-dir "checkpoints/ppo/${SLURM_JOB_ID:-local}" \
    --checkpoint-every 2000000 \
    --run-name "cluster-resume-${SLURM_JOB_ID:-local}"

echo "[resume] done"
