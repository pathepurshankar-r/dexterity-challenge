#!/bin/bash
#SBATCH --job-name=o4m-smoke
#SBATCH --partition=gpu-short
#SBATCH --account=bruce.maxwell
#SBATCH --gres=gpu:v100-sxm2:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/explorer/o4m_smoke_%j.out
#SBATCH --error=logs/explorer/o4m_smoke_%j.err

# O4M-SP GPU smoke: validates end-to-end pipeline on a GPU compute node.
# Diagnostic prints in trainer.py expose exactly where (if anywhere) any
# hang occurs. Should complete in 5-10 min if everything works.

set -euo pipefail
cd "$HOME/dexterity-challenge"

module purge
module load cuda/12.1.1

export PATH="$HOME/.local/bin:$PATH"
source .venv/bin/activate
if [[ -f .env ]]; then set -a; source .env; set +a; fi

mkdir -p logs/explorer checkpoints/o4m/smoke

# Environment sanity
python -c "
import torch, sys
print(f'python: {sys.version.split()[0]}')
print(f'torch: {torch.__version__}')
print(f'cuda available: {torch.cuda.is_available()}')
print(f'cuda version: {torch.version.cuda}')
if torch.cuda.is_available():
    print(f'device: {torch.cuda.get_device_name(0)}')
    print(f'capability: {torch.cuda.get_device_capability(0)}')
"

echo "[smoke] starting training..."
python -u -m src.run.train_o4m \
    --config configs/o4m_smoke.yaml \
    --no-wandb

echo "[smoke] done"
