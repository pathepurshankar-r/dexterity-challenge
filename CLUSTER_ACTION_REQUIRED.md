# Cluster action required — Phase 7+8 merged training

**What:** Submit the 40 M-step PPO training job to Explorer in two 24 h
parts with a SLURM dependency. Runs in the background; you don't need
to keep the ssh session open.

**Why:** Phase 7a local smoke passed (50 k steps, reward trending up,
KL stable, value function learning). Ready for full-scale training on
Explorer's GPU. Tooling is all in place; this one action submits the
first cluster job.

**Expected timeline:** ~36 – 48 h wall clock total (two sequential 24 h
slots with queue wait between). Progress visible on W&B in real time.

---

## One-time setup on Explorer (do this first, only once)

```bash
# 1. SSH in
ssh <your-neu-username>@login.explorer.northeastern.edu

# 2. Clone or pull the repo
cd $HOME
# First time:
git clone https://github.com/pathepurshankar-r/dexterity-challenge.git
cd dexterity-challenge
git checkout feature/GOPT

# Or if already cloned (skip clone, do this instead):
cd $HOME/dexterity-challenge
git fetch origin
git checkout feature/GOPT
git pull origin feature/GOPT

# 3. Discover the Explorer-specific module + partition names (do this once, share with Claude)
module avail anaconda3   2>&1 | head
module avail cuda        2>&1 | head
sinfo --summarize         # which partition has A100/V100 GPUs
sacctmgr show user $USER format=account  # your SLURM account if needed
# If the partition/GPU type in scripts/explorer/train_part*.sbatch don't match Explorer's
# actual names, edit the #SBATCH lines. Common values to replace:
#   --partition=gpu               → your partition name
#   --gres=gpu:a100:1             → gpu:v100:1 if no A100 available
#   Add: --account=<your-account> if Explorer requires one

# 4. Create the conda env (one-time)
module load anaconda3/2024.06
conda env create -f environment.yml        # ~5 min, installs torch-cuda + sb3-contrib
conda activate dexterity-gopt

# 5. Test the env
python -c "import torch; print('cuda available:', torch.cuda.is_available())"
# If this prints True, you're good.

# 6. W&B login (one-time)
# Get your API key from https://wandb.ai/authorize
export WANDB_API_KEY=<paste-your-key>
wandb login --relogin             # writes ~/.netrc
# Also paste into local .env so sbatch auto-sources it (gitignored):
# echo "WANDB_API_KEY=<your-key>" >> .env
```

## Submit the training jobs

```bash
cd $HOME/dexterity-challenge
mkdir -p logs/explorer checkpoints/ppo

# Submit part 1 (0 → 20M steps)
JOB1=$(sbatch --parsable scripts/explorer/train_part1.sbatch)
echo "part 1 queued as $JOB1"

# Submit part 2 — depends on part 1 finishing successfully
sbatch --dependency=afterok:$JOB1 scripts/explorer/train_part2.sbatch

# Check queue
squeue -u $USER
```

## Monitor

```bash
# Live job log (on Explorer):
tail -f logs/explorer/ppo_p1_${JOB1}.out

# Weights & Biases dashboard:
#   → https://wandb.ai/<your-entity>/dexterity-gopt
#   → watch rollout/ep_rew_mean, rollout/ep_len_mean, train/approx_kl

# Per-checkpoint sim eval (after a checkpoint lands):
python scripts/explorer/eval_checkpoint.py \
    --ckpt checkpoints/ppo/ppo_final_20000000.zip \
    --sim-episodes 100 \
    --dev-canary 2                # optional: 2 live dev games to catch sim drift

# Rough progress gates:
#   step  1M: ep_rew_mean should exceed BC baseline (~0.4)
#   step  5M: density mean over 100 sim episodes should be > 0.45
#   step 20M (end of part 1): density mean > 0.55 (Phase 8 gate)
# If step-5M eval is < 0.40, KILL the job and debug — something's off.
```

## Pull artefacts back to local

After training is done, from your **local** machine:

```bash
rsync -avz --progress \
    <your-neu-username>@login.explorer.northeastern.edu:dexterity-challenge/checkpoints/ppo/ \
    ./checkpoints/ppo/

rsync -avz \
    <your-neu-username>@login.explorer.northeastern.edu:dexterity-challenge/logs/explorer/ \
    ./logs/explorer/

rsync -avz \
    <your-neu-username>@login.explorer.northeastern.edu:dexterity-challenge/results/ \
    ./results/
```

## Tell Claude Code when done

Message something like:

> cluster done, ppo_final_40000000.zip rsync'd to ./checkpoints/ppo/
> eval on best ckpt: IQM=0.XX

Claude Code then picks up Phase 9a (RL compete eval) from that checkpoint.

## Gate (after both parts complete)

Best checkpoint's 100-episode sim density ≥ **0.55**. If missed, we run
a 20 M fine-tune from the best 20M checkpoint with lr 1e-5 flat
(not yet scripted — will emit a second `CLUSTER_ACTION_REQUIRED.md`).

## Common issues

* **Conda env create fails on `pytorch-cuda=12.1`** → swap to `pytorch-cuda=11.8`
  in `environment.yml` or load Explorer's matching CUDA module.
* **W&B `wandb: ERROR Unable to resolve`** → compute node lacks internet;
  set `WANDB_MODE=offline` in `.env`, and after the job run
  `wandb sync --sync-all` from a login node.
* **`SLURM_JOB_ID unset`** → you're running the sbatch script directly.
  Submit with `sbatch`, not `bash`.
* **A100 not available** → change `--gres=gpu:a100:1` to `gpu:v100:1` in
  the sbatch. Training will be ~40 % slower but still finishes inside
  48 h.
