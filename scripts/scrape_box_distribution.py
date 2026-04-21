"""Phase 6b — Scrape the empirical box-size distribution from dev mode.

Runs ``--games`` dev-mode games (default 200) with the Phase-4 DBLF agent,
up to ``--concurrent`` concurrent games (default 2, matching the API's
``max 2 concurrent games per key`` rule). For every unique ``box_id``
seen across ``/start`` and ``/place`` responses, logs
``{id, dimensions, weight}`` to ``data/box_distribution.jsonl``.

Dev mode is unlimited — this scrape does NOT touch the compete budget.

Outputs:
* ``data/box_distribution.jsonl`` — one JSON line per unique box.
* ``data/box_distribution_stats.json`` — aggregate stats.
* ``data/box_distribution_stats.png`` — histograms.

Usage:
    uv run python scripts/scrape_box_distribution.py --games 200 --concurrent 2

The script resumes gracefully: if the JSONL already exists, existing IDs
are skipped and the run just tops up to the target.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys
import threading
import time
from pathlib import Path
from queue import Queue
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.api.client import DexterityAPIError, DexterityClient
from src.api.logging import GameLogger
from src.heuristic.agent import ExtremePointsDBLFAgent
from src.run.play_heuristic import _state_from_placed_boxes

DEFAULT_OUT = Path("data/box_distribution.jsonl")
DEFAULT_STATS = Path("data/box_distribution_stats.json")
DEFAULT_PLOT = Path("data/box_distribution_stats.png")


def _play_one_dev_game(client: DexterityClient, game_num: int, total_games: int) -> list[dict]:
    """Play one dev-mode game with DBLF. Returns list of unique boxes seen."""
    agent = ExtremePointsDBLFAgent()
    boxes: dict[str, dict] = {}

    start = client.start(mode="dev")
    gid = start["game_id"]
    cb = start.get("current_box")
    if cb and cb.get("id"):
        boxes[cb["id"]] = {"id": cb["id"], "dimensions": cb["dimensions"], "weight": cb.get("weight")}

    placed_boxes: list[dict[str, Any]] = []
    placed_count = 0
    with GameLogger.create(mode="dev", game_id=gid) as log:
        log.event("start", {**start, "agent": "dblf_scrape"})
        current = cb
        while current is not None:
            state = _state_from_placed_boxes(placed_boxes)
            action = agent(current, None, state)
            if action is None:
                client.stop(gid)
                break
            pos, quat = action
            log.event("place_request", {"box_id": current["id"], "position": list(pos), "orientation_wxyz": list(quat)})
            try:
                resp = client.place(gid, current["id"], list(pos), list(quat))
            except DexterityAPIError as e:
                log.event("place_error", {"error": str(e), "code": e.code, "status": e.status})
                break
            log.event("place_response", resp)
            placed_boxes = resp.get("placed_boxes") or placed_boxes
            placed_count += 1
            nxt = resp.get("current_box")
            if isinstance(nxt, dict) and nxt.get("id"):
                boxes.setdefault(
                    nxt["id"], {"id": nxt["id"], "dimensions": nxt["dimensions"], "weight": nxt.get("weight")}
                )
            if resp.get("game_status") != "in_progress":
                break
            current = nxt
    print(f"  [{game_num}/{total_games}] {gid}: placed={placed_count} unique_boxes={len(boxes)}")
    return list(boxes.values())


def _load_existing(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    out: dict[str, dict] = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            b = json.loads(line)
        except json.JSONDecodeError:
            continue
        if b.get("id"):
            out[b["id"]] = b
    return out


def _append_new(path: Path, boxes: list[dict], known: dict[str, dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    added = 0
    with path.open("a") as f:
        for b in boxes:
            if b["id"] in known:
                continue
            f.write(json.dumps(b) + "\n")
            known[b["id"]] = b
            added += 1
    return added


def _compute_stats(boxes: list[dict]) -> dict:
    dims = [b["dimensions"] for b in boxes if b.get("dimensions")]
    axes = [[d[i] for d in dims] for i in range(3)]
    volumes = [d[0] * d[1] * d[2] for d in dims]
    weights = [b.get("weight") for b in boxes if b.get("weight") is not None]

    def stats(xs: list[float]) -> dict:
        if not xs:
            return {"n": 0}
        return {
            "n": len(xs),
            "min": min(xs),
            "max": max(xs),
            "mean": statistics.mean(xs),
            "median": statistics.median(xs),
            "stdev": statistics.stdev(xs) if len(xs) > 1 else 0.0,
        }

    return {
        "total_unique_boxes": len(boxes),
        "dim_x": stats(axes[0]),
        "dim_y": stats(axes[1]),
        "dim_z": stats(axes[2]),
        "volume_m3": stats(volumes),
        "weight_kg": stats(weights),
    }


def _plot_stats(boxes: list[dict], out_path: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("matplotlib not installed; skipping plot")
        return
    dims = np.array([b["dimensions"] for b in boxes if b.get("dimensions")])
    if dims.size == 0:
        return
    volumes = dims.prod(axis=1)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes[0, 0].hist(dims[:, 0], bins=40, color="tab:blue", alpha=0.7)
    axes[0, 0].set_title(f"dim x (m) — mean {dims[:, 0].mean():.3f}")
    axes[0, 1].hist(dims[:, 1], bins=40, color="tab:green", alpha=0.7)
    axes[0, 1].set_title(f"dim y (m) — mean {dims[:, 1].mean():.3f}")
    axes[1, 0].hist(dims[:, 2], bins=40, color="tab:orange", alpha=0.7)
    axes[1, 0].set_title(f"dim z (m) — mean {dims[:, 2].mean():.3f}")
    axes[1, 1].hist(volumes, bins=40, color="tab:red", alpha=0.7)
    axes[1, 1].set_title(f"volume (m³) — mean {volumes.mean():.4f}, total n={len(dims)}")
    for ax in axes.flat:
        ax.grid(True, alpha=0.3)
    fig.suptitle("Dexterity empirical box distribution (dev-mode scrape)")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=90)
    plt.close(fig)


def _worker(client: DexterityClient, work_q: Queue[int], total_games: int,
            known: dict[str, dict], out_path: Path, lock: threading.Lock) -> None:
    while True:
        game_num = work_q.get()
        if game_num is None:
            return
        try:
            boxes = _play_one_dev_game(client, game_num, total_games)
            with lock:
                added = _append_new(out_path, boxes, known)
                if added:
                    print(f"      (+{added} new unique boxes; total={len(known)})")
        except Exception as exc:
            print(f"  [{game_num}/{total_games}] ERROR: {exc}")
        finally:
            work_q.task_done()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--concurrent", type=int, default=2,
                    help="max concurrent games (API cap is 2 per key)")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--stats", type=Path, default=DEFAULT_STATS)
    ap.add_argument("--plot", type=Path, default=DEFAULT_PLOT)
    args = ap.parse_args()

    client = DexterityClient.from_env()
    client.stop_all_in_progress()

    known = _load_existing(args.out)
    print(f"[scrape] target={args.games} games, {args.concurrent} concurrent, "
          f"existing unique boxes on disk: {len(known)}")

    work_q: Queue[int] = Queue()
    for i in range(1, args.games + 1):
        work_q.put(i)

    lock = threading.Lock()
    threads = [
        threading.Thread(target=_worker, args=(client, work_q, args.games, known, args.out, lock), daemon=True)
        for _ in range(args.concurrent)
    ]
    for t in threads:
        t.start()

    # Sentinel for workers
    for _ in range(args.concurrent):
        work_q.put(None)  # type: ignore[arg-type]

    for t in threads:
        t.join()

    all_boxes = list(known.values())
    stats = _compute_stats(all_boxes)
    args.stats.write_text(json.dumps(stats, indent=2))
    _plot_stats(all_boxes, args.plot)

    print(f"[scrape] done. total unique boxes: {stats['total_unique_boxes']}")
    print(f"[scrape] dim x mean: {stats['dim_x'].get('mean', 0):.3f}  "
          f"y mean: {stats['dim_y'].get('mean', 0):.3f}  "
          f"z mean: {stats['dim_z'].get('mean', 0):.3f}")
    print(f"[scrape] volume mean: {stats['volume_m3'].get('mean', 0):.4f} m³")
    print(f"[scrape] wrote {args.out}, {args.stats}, {args.plot}")


if __name__ == "__main__":
    main()
