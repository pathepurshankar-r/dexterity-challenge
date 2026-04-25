#!/bin/bash
#SBATCH --job-name=wb-o4m-A
#SBATCH --partition=short
#SBATCH --account=bruce.maxwell
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=08:00:00
#SBATCH --output=logs/explorer/wb_o4m_A_%j.out
#SBATCH --error=logs/explorer/wb_o4m_A_%j.err

# W&B bridge for Experiment A (paper-pure, H200).
# short partition has outbound internet; compute nodes do not.
# Watches checkpoints/o4m/exp_A/tb/ and streams to wandb.ai.
#
# Submit after job 6332963 starts (or with --dependency=after:6332963):
#   sbatch --dependency=after:6332963 scripts/explorer/wandb_bridge_o4m_A.sbatch

set -euo pipefail
cd "$HOME/dexterity-challenge"

source .venv/bin/activate
if [[ -f .env ]]; then set -a; source .env; set +a; fi

TB_DIR="checkpoints/o4m/exp_A/tb"
WB_NAME="o4m-exp-A-${SLURM_JOB_ID:-local}"
POLL=60

echo "[bridge-A] watching $TB_DIR → wandb project dexterity-o4m"
echo "[bridge-A] testing outbound connectivity..."
if ! curl -sS --max-time 10 -o /dev/null https://api.wandb.ai/; then
    echo "[bridge-A] NO INTERNET — wrong partition?"
    exit 1
fi

# Wait up to 15 min for training job to create TB events
WAIT_DEADLINE=$((SECONDS + 900))
until [[ -d "$TB_DIR" ]] && ls "$TB_DIR"/events.out.tfevents.* >/dev/null 2>&1; do
    (( SECONDS > WAIT_DEADLINE )) && { echo "tb dir not created in 15min"; exit 1; }
    sleep 20
done
echo "[bridge-A] tb dir live at $TB_DIR"

exec python scripts/explorer/tb_to_wandb_live.py \
    --tb-dir "$TB_DIR" \
    --project "dexterity-o4m" \
    --name "$WB_NAME" \
    --poll "$POLL" \
    --idle-exit 3600
