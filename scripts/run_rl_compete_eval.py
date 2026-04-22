"""Play N compete games with a trained MaskablePPO policy + runtime
strict stability filter. Robust variant of ``api_bridge.play_many_games``:
saves results incrementally after every game, isolates per-game
exceptions so one crash doesn't take down the whole batch.

Usage:
    python scripts/run_rl_compete_eval.py \\
        --ckpt checkpoints/ppo/cluster-6268123/ppo_ckpt_4000000_steps.zip \\
        --n-games 5 \\
        --support-min 0.90 \\
        --overhang-max 0.15 \\
        --top-k 24 \\
        --out results/rl_compete_strict90_4M.json
"""
from __future__ import annotations

import argparse
import json
import os
import traceback
from dataclasses import asdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
import sys as _sys
if str(REPO) not in _sys.path:
    _sys.path.insert(0, str(REPO))
os.chdir(REPO)

# Load .env
env_file = REPO / ".env"
if env_file.exists():
    for line in env_file.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

import numpy as np
from sb3_contrib import MaskablePPO

from src.api.client import DexterityClient
from src.rl.gopt_adapter.api_bridge import play_rl_game


def iqm(x: np.ndarray) -> float:
    x = np.sort(x)
    lo, hi = int(0.25 * len(x)), int(0.75 * len(x))
    return float(x[lo:hi].mean() if hi > lo else x.mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n-games", type=int, default=10)
    ap.add_argument("--mode", default="compete", choices=["dev", "compete"])
    ap.add_argument("--support-min", type=float, default=0.95)
    ap.add_argument("--overhang-max", type=float, default=0.10)
    ap.add_argument("--top-k", type=int, default=24)
    ap.add_argument("--use-6-ori", action="store_true", default=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-strict", action="store_true",
                    help="Disable runtime strict filter (for baselines)")
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    policy = MaskablePPO.load(args.ckpt, device="cpu")
    client = DexterityClient.from_env()
    stopped = client.stop_all_in_progress()
    if stopped:
        print(f"[runner] stopped {len(stopped)} orphan games before starting: {stopped}")

    results: list[dict] = []
    flt_label = "no-filter" if args.no_strict else f"strict≥{args.support_min:.2f}"

    for i in range(args.n_games):
        try:
            r = play_rl_game(
                policy=policy,
                client=client,
                mode=args.mode,
                use_6_orientations=args.use_6_ori,
                deterministic=True,
                strict_filter=not args.no_strict,
                support_min=args.support_min,
                overhang_max=args.overhang_max,
                strict_top_k=args.top_k,
            )
            d = asdict(r)
            results.append(d)
            reason = r.termination_reason or "completed"
            err = f" err={r.error[:30]}" if r.error else ""
            print(
                f"[runner] [{flt_label}] game {i+1}/{args.n_games}: "
                f"{r.game_id[:8]}... density={r.final_density:.4f} "
                f"boxes={r.boxes_placed} reason={reason}{err}",
                flush=True,
            )
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            print(f"[runner] game {i+1} CRASHED: {err_msg}", flush=True)
            traceback.print_exc()
            # Stop any still-running game so we don't leak budget
            try:
                client.stop_all_in_progress()
            except Exception:
                pass
            results.append({
                "game_id": "?",
                "mode": args.mode,
                "final_density": 0.0,
                "boxes_placed": 0,
                "game_status": "crashed",
                "density_trace": [],
                "n_boxes_trace": [],
                "termination_reason": "runner_exception",
                "error": err_msg,
            })

        # Incremental save after every game so a crash later doesn't
        # lose the earlier data.
        out_path.write_text(json.dumps(results, indent=2))

    # Final summary
    real = [r for r in results if r["game_status"] != "crashed"]
    if real:
        dens = np.array([r["final_density"] for r in real])
        boxes = np.array([r["boxes_placed"] for r in real])
        cascades = sum(1 for r in real if r.get("termination_reason") == "unstable")
        print()
        print(f"=== Summary ({len(real)}/{args.n_games} games, filter={flt_label}) ===")
        print(f"  density: mean={dens.mean():.4f}  median={np.median(dens):.4f}  IQM={iqm(dens):.4f}")
        print(f"           range [{dens.min():.4f}, {dens.max():.4f}]  std={dens.std():.4f}")
        print(f"  boxes:   mean={boxes.mean():.1f}  range=[{boxes.min()}, {boxes.max()}]")
        print(f"  cascades: {cascades}/{len(real)}")
    print(f"[runner] wrote {out_path}")


if __name__ == "__main__":
    main()
