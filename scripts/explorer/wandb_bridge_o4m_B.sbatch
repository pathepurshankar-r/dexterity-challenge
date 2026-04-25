#!/bin/bash
#SBATCH --job-name=wb-o4m-B
#SBATCH --partition=short
#SBATCH --account=bruce.maxwell
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=08:00:00
#SBATCH --output=logs/explorer/wb_o4m_B_%j.out
#SBATCH --error=logs/explorer/wb_o4m_B_%j.err

# W&B bridge for Experiment B (dexterity-adapted, A100).

set -euo pipefail
cd "$HOME/dexterity-challenge"

source .venv/bin/activate
if [[ -f .env ]]; then set -a; source .env; set +a; fi

TB_DIR="checkpoints/o4m/exp_B/tb"
WB_NAME="o4m-exp-B-${SLURM_JOB_ID:-local}"
POLL=60

echo "[bridge-B] watching $TB_DIR → wandb project dexterity-o4m"
if ! curl -sS --max-time 10 -o /dev/null https://api.wandb.ai/; then
    echo "[bridge-B] NO INTERNET — wrong partition?"; exit 1
fi

WAIT_DEADLINE=$((SECONDS + 900))
until [[ -d "$TB_DIR" ]] && ls "$TB_DIR"/events.out.tfevents.* >/dev/null 2>&1; do
    (( SECONDS > WAIT_DEADLINE )) && { echo "tb dir not created in 15min"; exit 1; }
    sleep 20
done
echo "[bridge-B] tb dir live"

exec python scripts/explorer/tb_to_wandb_live.py \
    --tb-dir "$TB_DIR" \
    --project "dexterity-o4m" \
    --name "$WB_NAME" \
    --poll "$POLL" \
    --idle-exit 3600
