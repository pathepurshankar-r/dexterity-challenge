#!/bin/bash
#SBATCH --job-name=o4m-resume
#SBATCH --partition=gpu
#SBATCH --account=bruce.maxwell
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/explorer/o4m_resume_%j.out
#SBATCH --error=logs/explorer/o4m_resume_%j.err

# Generic resume sbatch for any O4M experiment.
# Required env vars:
#   EXP     - experiment letter: A, B, or C
#   CKPT    - path to checkpoint .pt file (relative to repo root)
#             e.g. checkpoints/o4m/exp_B/ppo_ckpt_4000000_steps.pt
#             if omitted, picks the latest checkpoint automatically.
#
# Submit:
#   sbatch --export=ALL,EXP=B scripts/explorer/resume_o4m.sbatch
#   sbatch --export=ALL,EXP=A --gres=gpu:h200:1 scripts/explorer/resume_o4m.sbatch

set -euo pipefail
cd "$HOME/dexterity-challenge"

: "${EXP:?EXP required (A, B, or C)}"
CONFIG="configs/o4m_${EXP}.yaml"
CKPT_DIR="checkpoints/o4m/exp_${EXP}"

# Auto-pick latest checkpoint if CKPT not set
if [[ -z "${CKPT:-}" ]]; then
    CKPT=$(ls "$CKPT_DIR"/ppo_ckpt_*_steps.pt 2>/dev/null | sort -V | tail -1 || true)
    if [[ -z "$CKPT" ]]; then
        echo "[resume] No checkpoint found in $CKPT_DIR — cannot resume. Run train_o4m_${EXP}.sbatch for a fresh start."
        exit 1
    fi
fi
echo "[resume] Exp=$EXP  Config=$CONFIG  Resume=$CKPT"

module purge
module load cuda/12.1.1
export PATH="$HOME/.local/bin:$PATH"
source .venv/bin/activate

if [[ -f .env ]]; then set -a; source .env; set +a; fi

mkdir -p logs/explorer "$CKPT_DIR"

python -m src.run.train_o4m \
    --config "$CONFIG" \
    --resume "$CKPT" \
    --no-wandb \
    --n-envs 16

echo "[resume] done — latest checkpoint at $CKPT_DIR/"
