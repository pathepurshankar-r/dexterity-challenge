"""Diagnostic: which RL placements does our sim call 'stable' that the
server then cascades?

For each compete game we played today, walk the log step by step:
  - Build the local SimState from all placements SO FAR
  - For the next placement we requested, compute our strict-check
    verdicts (support_frac, overhang, COM-in-hull)
  - Compare to what actually happened server-side (was the game
    terminated `unstable` immediately after this placement?)

The hypothesis: our strict check's thresholds (support_min=0.80,
overhang_max=0.20) are too loose. If the cascade-triggering placements
all have support_frac ~ 0.80–0.90 according to our sim, tightening the
threshold to 0.95 should make the policy avoid them at runtime.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from src.sim.heightmap import DEFAULT_SUPPORT_TOL_M
from src.sim.simulator import SimState, apply_placement, orientation_from_quat
from src.sim.stability import is_stable_strict


@dataclass
class PlacementDiagnostic:
    game_id: str
    step: int
    box_id: str
    is_terminal: bool  # this placement triggered `unstable`?
    requested_pos: list[float]
    server_final_pos: list[float] | None  # None if this placement was terminal
    requested_dims: list[float]
    z_base: float  # bottom-face z of the box footprint
    support_frac: float | None
    strict_verdict: str  # 'ok', 'insufficient_support', etc.
    our_is_stable: bool
    server_termination_reason: str | None


def classify_placement(
    state_before: SimState,
    dims: list[float],
    requested_pos: list[float],
    requested_quat: list[float],
) -> tuple[float | None, str, bool, float]:
    """Compute (support_frac, strict_verdict, is_stable, z_base) for a
    placement against the pre-placement state."""
    hm = state_before.heightmap
    orient = orientation_from_quat(requested_quat, snap_to_nearest=True)
    if orient is None:
        return None, "bad_quat", False, 0.0

    wdx, wdy, wdz = orient.rotated_dims(tuple(dims))
    cx, cy, cz = requested_pos
    x0 = cx - wdx / 2
    y0 = cy - wdy / 2
    x1 = cx + wdx / 2
    y1 = cy + wdy / 2
    z_base = cz - wdz / 2

    # Support frac even if z_base <= tol (floor)
    try:
        support_frac = hm.support_fraction(x0, y0, x1, y1, z_base, DEFAULT_SUPPORT_TOL_M)
    except Exception:
        support_frac = None

    is_stable, reason = is_stable_strict(hm, x0, y0, x1, y1, z_base)
    return support_frac, reason, is_stable, z_base


def state_from_placed(placed_boxes: list[dict]) -> SimState:
    """Replay logged placed_boxes through the local sim."""
    from src.run.play_heuristic import _state_from_placed_boxes as impl
    return impl(placed_boxes)


def analyze_game(log_path: Path) -> list[PlacementDiagnostic]:
    events = [json.loads(l) for l in log_path.read_text().splitlines()]
    game_id = None
    diagnostics: list[PlacementDiagnostic] = []

    # Snapshot of placed_boxes BEFORE each place_request
    # The sequence is: place_request → place_response (which returns the new
    # placed_boxes list including the just-placed box if successful).
    # So "placed_boxes before step N" = placed_boxes AFTER step N-1's response
    # (or empty for the first step).
    pending_req: dict | None = None
    placed_boxes_so_far: list[dict] = []
    step = 0

    for e in events:
        kind = e["kind"]
        payload = e["payload"]

        if kind == "start":
            game_id = payload.get("game_id") or log_path.stem
        elif kind == "place_request":
            pending_req = payload
            step += 1
        elif kind == "place_response":
            assert pending_req is not None
            new_placed = payload.get("placed_boxes") or placed_boxes_so_far
            term = payload.get("termination_reason")
            status = payload.get("game_status", "in_progress")
            # A terminal `unstable` response means the requested placement
            # was the one that caused the cascade. The placed_boxes in that
            # response is the post-cascade settlement — use server_final_pos
            # from the last element if it matches our requested box_id.
            is_terminal = (status != "in_progress" and term == "unstable")

            # Compute what our sim says about this placement, given the
            # state BEFORE it was placed
            state_before = state_from_placed(placed_boxes_so_far)
            support_frac, verdict, our_stable, z_base = classify_placement(
                state_before,
                pending_req["position"] and pending_req.get("dims")  # fallback
                or [0, 0, 0],  # placeholder
                pending_req["position"],
                pending_req["orientation_wxyz"],
            )
            # The request didn't include dims; fetch from the response's
            # placed_boxes last entry (server echoes dims). If not found,
            # fall back to matching box_id across older entries.
            dims = None
            for pb in (payload.get("placed_boxes") or [])[::-1]:
                if pb.get("id") == pending_req["box_id"]:
                    dims = pb.get("dimensions")
                    break
            if dims is None:
                # Try reading current_box from the PRIOR response
                for pe in reversed(events[:events.index(e)]):
                    if pe["kind"] == "place_response":
                        cb = pe["payload"].get("current_box")
                        if cb and cb.get("id") == pending_req["box_id"]:
                            dims = cb["dimensions"]
                            break
                    elif pe["kind"] == "start":
                        cb = pe["payload"].get("current_box")
                        if cb and cb.get("id") == pending_req["box_id"]:
                            dims = cb["dimensions"]
                            break

            if dims is None:
                # Can't classify without dims — skip
                placed_boxes_so_far = new_placed
                pending_req = None
                continue

            support_frac, verdict, our_stable, z_base = classify_placement(
                state_before,
                dims,
                pending_req["position"],
                pending_req["orientation_wxyz"],
            )

            server_final_pos = None
            if not is_terminal:
                # Extract server's settled position for this box
                for pb in (payload.get("placed_boxes") or [])[::-1]:
                    if pb.get("id") == pending_req["box_id"]:
                        server_final_pos = pb.get("position")
                        break

            diagnostics.append(PlacementDiagnostic(
                game_id=game_id or "?",
                step=step,
                box_id=pending_req["box_id"],
                is_terminal=is_terminal,
                requested_pos=pending_req["position"],
                server_final_pos=server_final_pos,
                requested_dims=dims,
                z_base=z_base,
                support_frac=support_frac,
                strict_verdict=verdict,
                our_is_stable=our_stable,
                server_termination_reason=term,
            ))

            placed_boxes_so_far = new_placed
            pending_req = None

    return diagnostics


def main() -> None:
    logs_dir = Path("logs")
    # RL compete eval ran between 2026-04-22T03:31 and T03:42
    rl_compete_logs = sorted(logs_dir.glob("20260422T03*_compete_g_*.jsonl"))
    print(f"Analyzing {len(rl_compete_logs)} RL compete games")
    print()

    all_diags: list[PlacementDiagnostic] = []
    for log in rl_compete_logs:
        try:
            diags = analyze_game(log)
        except Exception as exc:
            print(f"ERROR analyzing {log.name}: {exc}")
            continue
        all_diags.extend(diags)
        last = diags[-1] if diags else None
        if last is not None and last.is_terminal:
            print(f"{log.name[:20]}... {len(diags)} placements, "
                  f"TRIGGER z={last.z_base:.3f} support_frac={last.support_frac if last.support_frac is None else f'{last.support_frac:.3f}'} "
                  f"our_verdict='{last.strict_verdict}' our_stable={last.our_is_stable}")
        else:
            print(f"{log.name[:20]}... {len(diags)} placements (no terminal unstable found)")

    # -------- Aggregate analysis --------
    print()
    print("=" * 70)
    print("Aggregate analysis")
    print("=" * 70)

    terminal = [d for d in all_diags if d.is_terminal]
    non_terminal = [d for d in all_diags if not d.is_terminal]

    print(f"\nTotal placements analyzed: {len(all_diags)}")
    print(f"  Successful (non-terminal): {len(non_terminal)}")
    print(f"  Terminal (cascade-trigger): {len(terminal)}")

    # Compare the distribution of support_frac between cascade-triggers and successful placements
    def dist_stats(vals, name):
        vals = [v for v in vals if v is not None]
        if not vals:
            print(f"  {name}: (no data)")
            return
        vals = np.array(vals)
        print(f"  {name}: n={len(vals)}  "
              f"mean={vals.mean():.3f}  median={np.median(vals):.3f}  "
              f"p25={np.percentile(vals, 25):.3f}  p75={np.percentile(vals, 75):.3f}  "
              f"min={vals.min():.3f}  max={vals.max():.3f}")

    print("\n=== support_frac distribution ===")
    dist_stats([d.support_frac for d in non_terminal if d.z_base > 0.01], "Successful, off-floor (z>0.01)")
    dist_stats([d.support_frac for d in terminal], "Cascade-triggering")

    # Among cascade-triggers: how many did our sim call 'stable'?
    our_passed_but_cascaded = [d for d in terminal if d.our_is_stable]
    print(f"\n=== Cascade-triggers that our sim called STABLE ===")
    print(f"  {len(our_passed_but_cascaded)} / {len(terminal)} "
          f"({100*len(our_passed_but_cascaded)/max(1,len(terminal)):.0f}%)")
    for d in our_passed_but_cascaded:
        sf_str = f"{d.support_frac:.3f}" if d.support_frac is not None else "-"
        print(f"  game={d.game_id[:12]}  step={d.step}  z_base={d.z_base:.3f}  "
              f"support_frac={sf_str}  "
              f"verdict='{d.strict_verdict}'  pos={[round(p,3) for p in d.requested_pos]}")

    # Settlement jitter on successful placements: how far do boxes move post-settle?
    jitter_x, jitter_y, jitter_z = [], [], []
    for d in non_terminal:
        if d.server_final_pos is None or d.z_base <= 0.01:
            continue
        dx = d.server_final_pos[0] - d.requested_pos[0]
        dy = d.server_final_pos[1] - d.requested_pos[1]
        dz = d.server_final_pos[2] - d.requested_pos[2]
        jitter_x.append(dx)
        jitter_y.append(dy)
        jitter_z.append(dz)

    print("\n=== Settle jitter (successful, off-floor placements) ===")
    for name, jit in [("dx (mm)", jitter_x), ("dy (mm)", jitter_y), ("dz (mm)", jitter_z)]:
        jit_mm = [1000 * j for j in jit]
        dist_stats(jit_mm, name)

    # Now the question — what support_min threshold would have caught all cascade-triggers?
    print("\n=== Threshold tuning on support_min ===")
    successful_sf = sorted([d.support_frac for d in non_terminal if d.support_frac is not None and d.z_base > 0.01])
    terminal_sf = sorted([d.support_frac for d in terminal if d.support_frac is not None])
    for thresh in [0.80, 0.85, 0.90, 0.95, 0.98, 0.99]:
        n_successes_rejected = sum(1 for s in successful_sf if s < thresh)
        n_terminals_caught = sum(1 for s in terminal_sf if s < thresh)
        rate_success_reject = 100 * n_successes_rejected / max(1, len(successful_sf))
        rate_terminal_catch = 100 * n_terminals_caught / max(1, len(terminal_sf))
        print(f"  threshold={thresh:.2f}: would reject "
              f"{n_successes_rejected}/{len(successful_sf)} ({rate_success_reject:.0f}%) SUCCESSFUL placements, "
              f"catch {n_terminals_caught}/{len(terminal_sf)} ({rate_terminal_catch:.0f}%) cascade-triggers")


if __name__ == "__main__":
    main()
