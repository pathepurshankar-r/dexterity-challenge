"""Bridge tensorboard events (written by sb3 on a compute node) to a wandb
run (created on the login node which has internet access).

The compute nodes on Explorer don't have outbound internet, so
wandb.init() hangs on the auth ping and the offline writer never
flushes. But sb3 writes full tensorboard events to disk, and the login
node shares that disk and is properly authed to wandb.ai — so we replay
tb → wandb from the login node.

Run as:
    nohup python scripts/explorer/tb_to_wandb_live.py \\
        --tb-dir checkpoints/ppo/<JOB>/tb/MaskablePPO_1 \\
        --project dexterity-gopt \\
        --name cluster-<JOB> \\
        --poll 60 \\
        > /tmp/tb_to_wandb.log 2>&1 &

Leave it running while the SLURM job is alive. It exits on Ctrl-C or
when the tfevents file stops growing for `--idle-exit` seconds (default
3600 — covers job finish + final flush).
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import wandb
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tb-dir", type=Path, required=True, help="Directory with events.out.tfevents.*")
    ap.add_argument("--project", default="dexterity-gopt")
    ap.add_argument("--entity", default=None, help="W&B entity (team/user); None = default")
    ap.add_argument("--name", required=True, help="W&B run display name")
    ap.add_argument("--id", dest="run_id", default=None, help="If set, resume this W&B run id (else new run)")
    ap.add_argument("--poll", type=int, default=60, help="Re-scan tb events every N seconds")
    ap.add_argument("--idle-exit", type=int, default=3600, help="Exit after this many seconds with no new events")
    ap.add_argument("--config", type=str, default=None, help="Optional JSON string of config to log on init")
    args = ap.parse_args()

    if not args.tb_dir.exists():
        raise SystemExit(f"tb dir does not exist: {args.tb_dir}")

    cfg = {}
    if args.config:
        import json
        cfg = json.loads(args.config)

    run = wandb.init(
        project=args.project,
        entity=args.entity,
        name=args.name,
        id=args.run_id,
        config=cfg,
        resume="allow",
    )
    print(f"[bridge] wandb run url: {run.url}", flush=True)
    print(f"[bridge] polling {args.tb_dir} every {args.poll}s", flush=True)

    # wandb enforces monotonically-increasing steps per run; if we log
    # tag A through step N then log tag B at step < N, B gets dropped.
    # So we group every tag's scalars by step and emit one log call per
    # step, in step order. Track the max step we've uploaded so we can
    # skip steps already sent in a prior tick.
    max_step_logged = -1
    last_new_event_at = time.time()

    while True:
        ea = EventAccumulator(str(args.tb_dir), size_guidance={"scalars": 0})
        try:
            ea.Reload()
        except Exception as exc:
            print(f"[bridge] Reload failed: {exc}; retrying", flush=True)
            time.sleep(args.poll)
            continue

        scalar_tags = ea.Tags().get("scalars", [])
        by_step: dict[int, dict[str, float]] = {}
        for tag in scalar_tags:
            for ev in ea.Scalars(tag):
                if ev.step <= max_step_logged:
                    continue
                by_step.setdefault(ev.step, {})[tag] = ev.value

        new_events_this_tick = 0
        for step in sorted(by_step):
            wandb.log(by_step[step], step=step)
            new_events_this_tick += len(by_step[step])
            max_step_logged = step

        if new_events_this_tick:
            last_new_event_at = time.time()
            print(f"[bridge] +{new_events_this_tick} scalars across {len(by_step)} steps, max step={max_step_logged}", flush=True)
        elif time.time() - last_new_event_at > args.idle_exit:
            print(f"[bridge] no new events for {args.idle_exit}s — finishing run", flush=True)
            break

        time.sleep(args.poll)

    run.finish()


if __name__ == "__main__":
    main()
