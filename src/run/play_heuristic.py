"""Run a heuristic agent against the live Dexterity API.

Supports ``--agent naive|dblf`` (more variants in later phases). Each step:

    1. Get the current box from the API response.
    2. Rebuild a local SimState by replaying the API's placed_boxes list
       through apply_placement — this gives the agent the same view it would
       have during sim-only runs.
    3. Ask the agent for (position, quaternion) or None for /stop.
    4. Send /place (or /stop), log everything, continue.

In compete mode, API-returned positions are post-settlement; we best-effort
replay them, skipping any that our discretised sim refuses (rare, but
possible — a physics-settled box may land in a way our cell grid thinks
overlaps).
"""
from __future__ import annotations

import argparse
from typing import Any, Callable

from src.api.client import DexterityAPIError, DexterityClient
from src.api.logging import GameLogger
from src.sim.simulator import SimState, apply_placement, orientation_from_quat

AGENT_FACTORIES: dict[str, Callable[[], Any]] = {}

# Compete-mode physics settles boxes with a few mm of slop; the replay has to
# accept that. Widened bound tolerance + pre-clamp of centres keeps the sim's
# view of the world consistent with what the API reports back.
_SETTLING_SLOP_M = 5e-3

# One-shot stderr warning per session if replay ever fails — useful to know
# without spamming 400 lines during a game.
_replay_warned_once = False


def _register() -> None:
    from src.heuristic.agent import ExtremePointsDBLFAgent, MultiCriteriaAgent
    from src.heuristic.naive import NaiveFloorAgent

    AGENT_FACTORIES["naive"] = NaiveFloorAgent
    AGENT_FACTORIES["dblf"] = ExtremePointsDBLFAgent
    AGENT_FACTORIES["scorer"] = MultiCriteriaAgent


_register()


def _state_from_placed_boxes(placed_boxes: list[dict]) -> SimState:
    """Rebuild a SimState from the API's settled ``placed_boxes`` list.

    Compete-mode physics can settle a box a few mm below the floor or a
    fraction of a cell into a neighbour. We clamp each centre so the box
    fits inside the truck and sits at or above the floor, then apply with a
    widened bound tolerance. Replay failures (e.g. genuine overlap
    post-settling) are silently skipped so the rest of the state is still
    usable; a one-shot stderr line flags the condition globally.
    """
    global _replay_warned_once
    state = SimState()
    hm = state.heightmap
    failures = 0

    for pb in placed_boxes:
        dims = pb.get("dimensions")
        pos = pb.get("position")
        quat = pb.get("orientation_wxyz")
        if not (dims and pos and quat):
            failures += 1
            continue

        # Physics can rotate a box on settle (contact jitter: ~0.3°; cascades:
        # many degrees). Snap to the nearest canonical orientation so the box
        # is still represented in the sim even after a big rotation.
        orient = orientation_from_quat(quat, snap_to_nearest=True)
        if orient is None:
            failures += 1
            continue
        wdx, wdy, wdz = orient.rotated_dims(tuple(dims))
        cx, cy, cz = float(pos[0]), float(pos[1]), float(pos[2])
        # Clamp so the AABB fits inside the truck. Don't clamp downward on z
        # beyond "sitting on floor" — a physics-lifted box stays lifted.
        cx = max(wdx / 2, min(hm.depth_m - wdx / 2, cx))
        cy = max(wdy / 2, min(hm.width_m - wdy / 2, cy))
        cz = max(wdz / 2, cz)

        # After snapping, pass the canonical quat forward so apply_placement's
        # own (strict) orientation_from_quat also accepts it. The physical
        # inaccuracy from collapsing a tumbled box to axis-aligned is the
        # price we pay for keeping the box represented in the sim — better
        # than an invisible ghost the agent plans right through.
        try:
            apply_placement(
                state,
                pb.get("id", "?"),
                dims,
                [cx, cy, cz],
                list(orient.quaternion),
                bounds_tol_m=_SETTLING_SLOP_M,
            )
        except Exception:
            failures += 1
            continue

    if failures and not _replay_warned_once:
        import sys

        print(
            f"[play_heuristic] warning: {failures}/{len(placed_boxes)} settled "
            f"placed_boxes could not be replayed — subsequent decisions will plan "
            f"against an incomplete state view. (this message appears once per process)",
            file=sys.stderr,
        )
        _replay_warned_once = True
    return state


def run(
    agent_name: str = "naive",
    mode: str = "dev",
    max_boxes: int | None = None,
) -> float:
    if agent_name not in AGENT_FACTORIES:
        raise ValueError(
            f"unknown agent {agent_name!r}; choices={sorted(AGENT_FACTORIES)}"
        )

    client = DexterityClient.from_env()
    stopped = client.stop_all_in_progress()
    if stopped:
        print(f"stopped {len(stopped)} in-progress games: {stopped}")

    agent = AGENT_FACTORIES[agent_name]()
    start_resp = client.start(mode=mode)
    gid = start_resp["game_id"]
    print(
        f"game {gid} agent={agent_name} mode={mode} "
        f"boxes_remaining={start_resp.get('boxes_remaining')}"
    )

    with GameLogger.create(mode=mode, game_id=gid) as log:
        log.event("start", {**start_resp, "agent": agent_name})
        placed_boxes: list[dict[str, Any]] = []
        current = start_resp.get("current_box")
        density = 0.0
        placed = 0

        while current is not None:
            state = _state_from_placed_boxes(placed_boxes)
            action = agent(current, None, state)
            if action is None:
                log.event(
                    "stop_no_action",
                    {"placed": placed, "state_density": state.density},
                )
                resp = client.stop(gid)
                log.event("stop_response", resp)
                density = float(resp.get("density") or state.density)
                break
            pos, quat = action
            log.event(
                "place_request",
                {
                    "box_id": current["id"],
                    "position": list(pos),
                    "orientation_wxyz": list(quat),
                },
            )
            try:
                resp = client.place(gid, current["id"], list(pos), list(quat))
            except DexterityAPIError as e:
                log.event(
                    "place_error",
                    {"error": str(e), "code": e.code, "status": e.status},
                )
                raise
            log.event("place_response", resp)

            placed_boxes = resp.get("placed_boxes") or placed_boxes
            density = float(resp.get("density") or 0.0)
            placed += 1

            if resp.get("game_status") != "in_progress":
                break
            current = resp.get("current_box")
            if max_boxes is not None and placed >= max_boxes:
                log.event("stop_max_boxes", {"placed": placed})
                resp = client.stop(gid)
                log.event("stop_response", resp)
                break

        print(f"game {gid} done: placed={placed} density={density:.4f}")
        return density


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", choices=sorted(AGENT_FACTORIES), default="naive")
    ap.add_argument("--mode", choices=["dev", "compete"], default="dev")
    ap.add_argument("--max-boxes", type=int, default=None)
    args = ap.parse_args()
    run(args.agent, args.mode, args.max_boxes)


if __name__ == "__main__":
    main()
