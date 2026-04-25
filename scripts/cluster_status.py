#!/usr/bin/env python3
"""Live status monitor for O4M-SP cluster jobs.

Refreshes every 60 seconds (or --interval N seconds).
Connects via SSH to Explorer and shows:
  - Training job state, elapsed time, GPU
  - W&B bridge job state
  - Latest checkpoint step + estimated progress
  - Estimated time remaining (based on steps/s from elapsed)

Usage:
    python scripts/cluster_status.py
    python scripts/cluster_status.py --interval 30
    python scripts/cluster_status.py --once       # print once and exit
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from datetime import datetime

HOST = "pathepurshankar.r@login.explorer.northeastern.edu"
REPO = "~/dexterity-challenge"
EXPS = {
    "A":   {"job_hint": "o4m-exp-A",   "ckpt_dir": "checkpoints/o4m/exp_A",   "gpu": "H200", "total": 3_000_000},
    "B":   {"job_hint": "o4m-exp-B",   "ckpt_dir": "checkpoints/o4m/exp_B",   "gpu": "A100", "total": 3_000_000},
    "C":   {"job_hint": "o4m-exp-C",   "ckpt_dir": "checkpoints/o4m/exp_C",   "gpu": "A100", "total": 3_000_000},
    "A-H": {"job_hint": "o4m-exp-A-H", "ckpt_dir": "checkpoints/o4m/exp_A_H", "gpu": "H200", "total": 10_000_000},
    "B-H": {"job_hint": "o4m-exp-B-H", "ckpt_dir": "checkpoints/o4m/exp_B_H", "gpu": "H200", "total": 10_000_000},
    "C-H": {"job_hint": "o4m-exp-C-H", "ckpt_dir": "checkpoints/o4m/exp_C_H", "gpu": "H200", "total": 10_000_000},
}
WB_HINTS = {
    "A": "wb-o4m-A", "B": "wb-o4m-B", "C": "wb-o4m-C",
    "A-H": "wb-o4m-A-H", "B-H": "wb-o4m-B-H", "C-H": "wb-o4m-C-H",
}


def ssh(cmd: str) -> str:
    result = subprocess.run(
        ["ssh", "-o", "ConnectTimeout=10", "-o", "BatchMode=yes", HOST, cmd],
        capture_output=True, text=True,
    )
    return result.stdout.strip()


def get_cluster_data() -> dict:
    # Pass script as stdin over SSH to avoid quoting issues with multi-line commands
    remote_script = (
        f"cd {REPO}\n"
        'echo "=SQUEUE="\n'
        'squeue -u $USER -o "%.10i %.15j %.2t %.12M %.8R" --noheader 2>/dev/null\n'
        'echo "=SACCT="\n'
        'sacct -u $USER --starttime=$(date +%Y-%m-%d) '
        '--format=JobID,JobName,State,Elapsed --noheader 2>/dev/null '
        '| grep -v "extern\\|batch" | head -30\n'
        'echo "=CKPTS="\n'
        'for exp in A B C A_H B_H C_H; do\n'
        '  dir="checkpoints/o4m/exp_$exp"\n'
        '  latest=$(ls "$dir"/ppo_ckpt_*_steps.pt 2>/dev/null | sort -V | tail -1 || echo none)\n'
        '  echo "$exp $latest"\n'
        'done\n'
        'echo "=DISK="\n'
        'du -sh checkpoints/o4m/exp_A checkpoints/o4m/exp_B checkpoints/o4m/exp_C '
        'checkpoints/o4m/exp_A_H checkpoints/o4m/exp_B_H checkpoints/o4m/exp_C_H 2>/dev/null || true\n'
    )
    result = subprocess.run(
        ["ssh", "-o", "ConnectTimeout=10", "-o", "BatchMode=yes", HOST, "bash -s"],
        input=remote_script, capture_output=True, text=True,
    )
    raw = result.stdout.strip()
    return _parse_output(raw)


def _parse_output(raw: str) -> dict:
    sections: dict[str, list[str]] = {}
    current = None
    for line in raw.splitlines():
        if line.startswith("=") and line.endswith("="):
            current = line.strip("=")
            sections[current] = []
        elif current is not None and line.strip():
            sections[current].append(line.strip())

    jobs: dict[str, dict] = {}
    for line in sections.get("SQUEUE", []):
        parts = line.split()
        if len(parts) >= 5:
            jid, name, state, elapsed, reason = parts[0], parts[1], parts[2], parts[3], parts[4]
            jobs[name] = {"id": jid, "state": state, "elapsed": elapsed, "reason": reason,
                          "gres": parts[5] if len(parts) > 5 else ""}

    sacct: dict[str, dict] = {}
    for line in sections.get("SACCT", []):
        parts = line.split()
        if len(parts) >= 4:
            sacct[parts[1]] = {"id": parts[0], "state": parts[2], "elapsed": parts[3]}

    ckpts: dict[str, str] = {}
    for line in sections.get("CKPTS", []):
        parts = line.split()
        if len(parts) == 2:
            ckpts[parts[0]] = parts[1]

    disk: dict[str, str] = {}
    for line in sections.get("DISK", []):
        parts = line.split()
        if len(parts) == 2:
            exp = parts[1].split("/")[-1].replace("exp_", "")
            disk[exp] = parts[0]

    return {"jobs": jobs, "sacct": sacct, "ckpts": ckpts, "disk": disk}


def _ckpt_step(path: str) -> int:
    if path == "none" or not path:
        return 0
    import re
    m = re.search(r"ppo_ckpt_(\d+)_steps", path)
    return int(m.group(1)) if m else 0


def _elapsed_to_secs(elapsed: str) -> int:
    """Convert SLURM elapsed HH:MM:SS or D-HH:MM:SS to seconds."""
    try:
        if "-" in elapsed:
            days, rest = elapsed.split("-")
            parts = rest.split(":")
            return int(days) * 86400 + int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])
        parts = elapsed.split(":")
        if len(parts) == 3:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])
        if len(parts) == 2:
            return int(parts[0]) * 60 + int(parts[1])
    except Exception:
        pass
    return 0


STATE_COLORS = {
    "R": "\033[92m",   # green
    "PD": "\033[93m",  # yellow
    "CG": "\033[93m",
    "RUNNING": "\033[92m",
    "FAILED": "\033[91m",  # red
    "COMPLETED": "\033[96m",  # cyan
    "CANCELLED": "\033[91m",
}
RESET = "\033[0m"
BOLD = "\033[1m"


def _col(state: str) -> str:
    return STATE_COLORS.get(state, "") + state + RESET


def render(data: dict) -> str:
    jobs = data["jobs"]
    sacct = data["sacct"]
    ckpts = data["ckpts"]
    disk = data["disk"]

    lines = []
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines.append(f"\n{BOLD}O4M-SP Training Status{RESET}  (refreshed {now})")
    lines.append("=" * 72)

    # Header
    lines.append(f"{'Exp':<4} {'GPU':<6} {'Job ID':<10} {'State':<12} {'Elapsed':<12} "
                 f"{'Ckpt Step':<12} {'Progress':<10} {'ETA':<10} {'Disk'}")
    lines.append("-" * 72)

    for exp, info in EXPS.items():
        hint = info["job_hint"]
        gpu = info["gpu"]
        # bash loop uses underscores (A_H), dict uses dashes (A-H) for display
        bash_key = exp.replace("-", "_")
        ckpt_dir = info["ckpt_dir"].split("/")[-1].replace("exp_", "")

        # Find job entry (running or pending)
        job = jobs.get(hint) or {}
        # Also check sacct for recently finished jobs
        sacct_job = sacct.get(hint) or {}

        if job:
            jid = job["id"]
            state = job["state"]
            elapsed = job["elapsed"]
        elif sacct_job:
            jid = sacct_job["id"]
            state = sacct_job["state"]
            elapsed = sacct_job["elapsed"]
        else:
            jid, state, elapsed = "—", "?", "—"

        step = _ckpt_step(ckpts.get(bash_key, "none"))
        total = info["total"]
        pct = f"{100*step/total:.1f}%" if step > 0 else "—"

        # ETA estimate from elapsed + steps done
        eta_str = "—"
        if state == "R" and step > 0:
            elapsed_s = _elapsed_to_secs(elapsed)
            if elapsed_s > 0:
                steps_per_sec = step / elapsed_s
                remaining = total - step
                eta_s = remaining / steps_per_sec if steps_per_sec > 0 else 0
                h, m = divmod(int(eta_s), 3600)
                m //= 60
                eta_str = f"{h}h{m:02d}m"

        disk_str = disk.get(ckpt_dir, "—")

        state_display = _col(state) if state != "?" else "?"
        lines.append(
            f"{exp:<4} {gpu:<6} {jid:<10} {state_display:<20} {elapsed:<12} "
            f"{step:>10,}   {pct:<10} {eta_str:<10} {disk_str}"
        )

    lines.append("")
    lines.append(f"{BOLD}W&B Bridges{RESET}")
    lines.append("-" * 40)
    for exp, hint in WB_HINTS.items():
        job = jobs.get(hint) or sacct.get(hint) or {}
        state = job.get("state", "?")
        elapsed = job.get("elapsed", "—")
        jid = job.get("id", "—")
        lines.append(f"  {hint:<12} {jid:<10} {_col(state):<20} {elapsed}")

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="O4M-SP cluster status monitor")
    ap.add_argument("--interval", type=int, default=60, help="Refresh interval in seconds")
    ap.add_argument("--once", action="store_true", help="Print once and exit")
    args = ap.parse_args()

    while True:
        try:
            data = get_cluster_data()
            # Clear screen
            if not args.once:
                print("\033[2J\033[H", end="")
            print(render(data))
            if not args.once:
                print(f"Next refresh in {args.interval}s  (Ctrl+C to stop)")
        except KeyboardInterrupt:
            print("\nStopped.")
            sys.exit(0)
        except Exception as e:
            print(f"[error] {e}")

        if args.once:
            break
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
