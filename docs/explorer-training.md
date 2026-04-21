# Training on Northeastern's Explorer cluster

Step-by-step guide for running the RL training from a laptop checkout
to a trained model on Explorer. Follows the merged Phase-7+8 path —
no separate 500 k local run once Phase-7a smoke passes.

## Prerequisites

* NEU credentials for Explorer (`ssh <user>@login.explorer.northeastern.edu`).
* `conda` available on the login node (via `module load anaconda3`).
* W&B account + API key from https://wandb.ai/authorize.
* Local laptop has the repo, feature/GOPT branch, and passes
  `uv run pytest -q` (the Phase-6 work is the precondition for any
  cluster training).

## Why Explorer (vs. local)

Phase 7+8 runs 40 M env steps. At laptop-CPU speed (~200 fps) that's
~55 hours; on an A100 it's ~3 hours plus I/O. The cluster also gives
us real parallelism (16 envs vs 4 locally) which is what PPO needs for
stable training. Local CPU is fine for the Phase-7a 50 k smoke only.

## Setup (once)

### 1. Discover Explorer specifics

The sbatch scripts have placeholder `--partition=gpu` and
`--gres=gpu:a100:1` values. The first time you SSH in, find the real
names:

```bash
module avail anaconda3       # note the version tag
module avail cuda
sinfo --summarize            # partitions + their status
sinfo -o "%P %G" | sort -u   # partition → GPU type
sacctmgr show user $USER format=account    # your billing account (if required)
```

Edit `scripts/explorer/train_part*.sbatch` if the defaults don't match
your allocation:
- `--partition=<partition-with-gpus>`
- `--gres=gpu:<type>:1` — `a100`, `v100`, or whatever sinfo showed
- `--account=<your-account>` if Explorer requires an account argument
- `#SBATCH --time=24:00:00` — tighten if you've got a short-slot queue

### 2. Clone the repo on Explorer

```bash
cd $HOME
git clone https://github.com/pathepurshankar-r/dexterity-challenge.git
cd dexterity-challenge
git checkout feature/GOPT
```

### 3. Create the conda environment

```bash
module load anaconda3/2024.06           # tab-complete to find your version
conda env create -f environment.yml     # ~5 min
conda activate dexterity-gopt
python -c "import torch; print(torch.cuda.is_available())"
# Should print True. If False, load the matching CUDA module:
module load cuda/12.1
```

If `pytorch-cuda=12.1` isn't available, edit `environment.yml` to pin
`pytorch-cuda=11.8` (or whichever version your CUDA module provides),
then re-create the env (`conda env remove -n dexterity-gopt && conda env create -f environment.yml`).

### 4. W&B credentials

```bash
export WANDB_API_KEY=<paste-from-wandb.ai/authorize>
wandb login --relogin
```

Also mirror into `.env` so sbatch auto-sources it:
```bash
echo "WANDB_API_KEY=$WANDB_API_KEY" >> .env
```

## Running

### One-shot submit of both halves

```bash
cd $HOME/dexterity-challenge
mkdir -p logs/explorer checkpoints/ppo

JOB1=$(sbatch --parsable scripts/explorer/train_part1.sbatch)
sbatch --dependency=afterok:$JOB1 scripts/explorer/train_part2.sbatch
squeue -u $USER
```

### Monitoring

Three surfaces:

1. **Job stdout** — `tail -f logs/explorer/ppo_p1_${JOB1}.out`
2. **W&B live dashboard** — https://wandb.ai/\<your-entity\>/dexterity-gopt
3. **Per-checkpoint eval** — scheduled to run post-training via
   `scripts/explorer/eval_checkpoint.py`, but you can invoke it manually:

```bash
python scripts/explorer/eval_checkpoint.py \
    --ckpt checkpoints/ppo/ppo_final_20000000.zip \
    --sim-episodes 100 \
    --dev-canary 2
```

Dev canary games burn zero compete budget (dev is unlimited) and catch
sim-to-live drift before we commit compete games to the agent.

## Pulling results back

From your **local** machine after the jobs finish:

```bash
rsync -avz --progress \
    <user>@login.explorer.northeastern.edu:dexterity-challenge/checkpoints/ppo/ \
    ./checkpoints/ppo/
rsync -avz \
    <user>@login.explorer.northeastern.edu:dexterity-challenge/logs/explorer/ \
    ./logs/explorer/
rsync -avz \
    <user>@login.explorer.northeastern.edu:dexterity-challenge/results/ \
    ./results/
```

## Gate

Best checkpoint's 100-episode sim density ≥ **0.55**. If missed:
* check W&B curves — if `explained_variance` is still climbing and
  `ep_rew_mean` is still rising at step 40 M, submit a third 20 M
  fine-tune with lr 1e-5 flat.
* if curves have plateaued and density is stuck < 0.50, the reward
  formulation is the suspect — re-run with the other arm
  (`density_delta_with_maxx_shaping`, `lam_maxx_bonus=0.001`).

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `sbatch: error: invalid partition specified` | partition name wrong | `sinfo --summarize`, edit sbatch |
| `CUDA out of memory` | `num_envs=16` too many for V100 | drop to 8 in `configs/rl_cluster.yaml` |
| `ImportError: No module named stable_baselines3` | conda env not activated | `conda activate dexterity-gopt` in the sbatch (already there; check for typo) |
| W&B: `Unable to resolve wandb.ai` | compute-node no internet | set `WANDB_MODE=offline`; `wandb sync` from login after job |
| Job killed at exactly 24 h wall | hit SLURM time limit | the sbatch was designed for 24 h; verify `--time` matches partition limits |
| Policy collapses (ep_rew flat + ent_coef → 0) | reward signal too sparse | increase `ent_coef` 0.01 → 0.05 and restart |
