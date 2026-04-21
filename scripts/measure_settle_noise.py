"""Phase 6e — measure physics settle noise from Phase 5 compete logs.

For every compete-mode ``place_request`` + ``place_response`` pair in the
``logs/`` directory, compute the (x, y, z) delta between the position we
sent and the position the API returned as settled. Report per-axis mean,
stdev, p95, max. These σ values are what ``simulator.apply_placement``
will use as ``settle_noise_sigma`` during RL training — domain
randomisation so the policy learns to be robust to real physics drift.

Writes a JSON summary to ``configs/settle_noise_measured.json`` and
prints a block suitable for pasting into ``configs/rl_cluster.yaml``.

Dev-mode logs are skipped (no physics, zero delta by design).

Usage:
    uv run python scripts/measure_settle_noise.py
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

LOG_DIR = Path("logs")
OUT = Path("configs/settle_noise_measured.json")


def _extract_deltas(path: Path) -> list[tuple[float, float, float]]:
    """For a compete log, pair each sent placement with its first appearance in
    the subsequent response's placed_boxes, return per-axis deltas."""
    events = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        events.append(json.loads(line))

    # Skip non-compete games early.
    for ev in events:
        if ev.get("kind") == "start":
            if ev.get("payload", {}).get("mode") != "compete":
                return []
            break

    deltas = []
    pending_sent: dict[str, list[float]] = {}  # box_id -> sent center
    for ev in events:
        kind = ev.get("kind")
        pl = ev.get("payload", {})
        if kind == "place_request":
            pending_sent[pl["box_id"]] = list(pl["position"])
        elif kind == "place_response":
            pb = pl.get("placed_boxes") or []
            # For each placed box in the response, if we have a matching sent,
            # capture the delta once (use the settled position from this response).
            for b in pb:
                bid = b.get("id")
                if bid in pending_sent and bid not in [None]:
                    sx, sy, sz = pending_sent[bid]
                    tx, ty, tz = b["position"]
                    deltas.append((tx - sx, ty - sy, tz - sz))
                    del pending_sent[bid]  # only capture first-settled delta
    return deltas


def main() -> None:
    all_dx: list[float] = []
    all_dy: list[float] = []
    all_dz: list[float] = []
    games_processed = 0

    for path in sorted(LOG_DIR.glob("*_compete_*.jsonl")):
        deltas = _extract_deltas(path)
        if not deltas:
            continue
        games_processed += 1
        for dx, dy, dz in deltas:
            all_dx.append(dx)
            all_dy.append(dy)
            all_dz.append(dz)

    if not all_dx:
        print("No compete deltas found — Phase 5 must have logged compete games first.")
        return

    def axis(xs: list[float]) -> dict:
        abs_xs = sorted([abs(x) for x in xs])
        n = len(abs_xs)
        # Trimmed (drop top 10 % — removes cascade outliers so σ reflects
        # normal contact-settle slop, not post-collapse physics).
        keep = abs_xs[: int(n * 0.90)]
        # Symmetric reconstruction: treat the trimmed set as half-normal,
        # convert mean_abs to σ via σ ≈ 1.2533 × E[|X|] for X ~ N(0, σ²).
        mean_abs_trim = statistics.mean(keep) if keep else 0.0
        sigma_trim = mean_abs_trim * 1.2533
        return {
            "n": n,
            "mean_abs_m": statistics.mean(abs_xs),
            "stdev_m_raw": statistics.stdev(xs) if n > 1 else 0.0,
            "mean_abs_m_trim_90pct": mean_abs_trim,
            "sigma_m_trim_90pct": sigma_trim,  # recommended training σ
            "p95_abs_m": abs_xs[int(n * 0.95)] if n > 1 else abs_xs[-1],
            "p99_abs_m": abs_xs[int(n * 0.99)] if n > 1 else abs_xs[-1],
            "max_abs_m": abs_xs[-1],
        }

    summary = {
        "source": f"{games_processed} compete games in logs/",
        "total_placements": len(all_dx),
        "dx": axis(all_dx),
        "dy": axis(all_dy),
        "dz": axis(all_dz),
    }
    # Use trimmed-σ from each axis as the training recommendation —
    # excludes the cascade outliers that inflate raw stdev.
    summary["recommended_sigma_training"] = [
        round(summary["dx"]["sigma_m_trim_90pct"], 4),
        round(summary["dy"]["sigma_m_trim_90pct"], 4),
        round(summary["dz"]["sigma_m_trim_90pct"], 4),
    ]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, indent=2))

    print(f"Processed {games_processed} compete games, {summary['total_placements']} placements.")
    print(f"  dx: mean |Δ| = {summary['dx']['mean_abs_m']*1000:.1f} mm  stdev = {summary['dx']['stdev_m_raw']*1000:.1f} mm")
    print(f"  dy: mean |Δ| = {summary['dy']['mean_abs_m']*1000:.1f} mm  stdev = {summary['dy']['stdev_m_raw']*1000:.1f} mm")
    print(f"  dz: mean |Δ| = {summary['dz']['mean_abs_m']*1000:.1f} mm  stdev = {summary['dz']['stdev_m_raw']*1000:.1f} mm")
    print(f"\nRecommended training σ (trimmed to bottom 90 % — excludes cascade outliers):")
    print(f"  settle_noise_sigma: {summary['recommended_sigma_training']}")
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()
