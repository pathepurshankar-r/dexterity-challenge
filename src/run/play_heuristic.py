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
from src.sim.simulator import SimState, apply_placement

AGENT_FACTORIES: dict[str, Callable[[], Any]] = {}


def _register() -> None:
    from src.heuristic.agent import ExtremePointsDBLFAgent, MultiCriteriaAgent
    from src.heuristic.naive import NaiveFloorAgent

    AGENT_FACTORIES["naive"] = NaiveFloorAgent
    AGENT_FACTORIES["dblf"] = ExtremePointsDBLFAgent
    AGENT_FACTORIES["scorer"] = MultiCriteriaAgent


_register()


def _state_from_placed_boxes(placed_boxes: list[dict]) -> SimState:
    state = SimState()
    for pb in placed_boxes:
        try:
            apply_placement(
                state,
                pb["id"],
                pb["dimensions"],
                pb["position"],
                pb["orientation_wxyz"],
            )
        except Exception:
            # Best-effort replay; compete-mode settling can occasionally leave a
            # position our cell sim rejects. Skip and continue so the next step
            # still gets a mostly-correct view.
            continue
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
