#!/bin/bash
#SBATCH --job-name=wandb-bridge
#SBATCH --partition=short
#SBATCH --account=bruce.maxwell
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=08:00:00
#SBATCH --output=logs/explorer/wandb_bridge_%j.out
#SBATCH --error=logs/explorer/wandb_bridge_%j.err

# tb -> wandb.ai bridge as a CPU-only SLURM job. Compute nodes on gpu
# partition can't reach wandb.ai; login node kills long-running user
# processes; so park the bridge on the `short` partition where it gets
# full 8h walltime and (presumably) outbound internet.
#
# Env vars:
#   TB_DIR    (required)  checkpoints/ppo/<JOB>/tb/MaskablePPO_1
#   WB_NAME   (required)  e.g. cluster-6268123
#   WB_ID     (optional)  if set, resume that wandb run; otherwise new run
#   POLL      (default 60)
#
# Submit: sbatch --export=ALL,TB_DIR=checkpoints/ppo/6268123/tb/MaskablePPO_1,WB_NAME=cluster-6268123 scripts/explorer/wandb_bridge.sbatch

set -euo pipefail
cd "$HOME/dexterity-challenge"

: "${TB_DIR:?TB_DIR required (path to MaskablePPO_1 dir)}"
: "${WB_NAME:?WB_NAME required (e.g. cluster-<JOB>)}"
POLL="${POLL:-60}"

source .venv/bin/activate
if [[ -f .env ]]; then set -a; source .env; set +a; fi

echo "[bridge-job] testing outbound connectivity to api.wandb.ai..."
if ! curl -sS --max-time 10 -o /dev/null -w "HTTP %{http_code}\n" https://api.wandb.ai/ ; then
    echo "[bridge-job] NO INTERNET on this node — bridge must run on login node"
    exit 1
fi
echo "[bridge-job] internet ok"

# Wait for the training job's tb dir to appear (sb3 creates it after its
# own init, which can be 10-60s on a cold start). Give up after 10 min
# — at that point something is wrong with the training job itself.
echo "[bridge-job] waiting for tb dir: $TB_DIR"
WAIT_DEADLINE=$((SECONDS + 600))
until [[ -d "$TB_DIR" ]] && ls "$TB_DIR"/events.out.tfevents.* >/dev/null 2>&1; do
    if (( SECONDS > WAIT_DEADLINE )); then
        echo "[bridge-job] tb dir still missing after 10 min — aborting"
        exit 1
    fi
    sleep 15
done
echo "[bridge-job] tb dir is live, starting bridge"

EXTRA_ARGS=()
if [[ -n "${WB_ID:-}" ]]; then
    EXTRA_ARGS+=(--id "$WB_ID")
fi

exec python scripts/explorer/tb_to_wandb_live.py \
    --tb-dir "$TB_DIR" \
    --project "${WANDB_PROJECT:-dexterity-gopt}" \
    --name "$WB_NAME" \
    --poll "$POLL" \
    --idle-exit 3600 \
    "${EXTRA_ARGS[@]}"
