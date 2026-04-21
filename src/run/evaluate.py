"""N-game evaluation runner — Phase 5 compete eval and general benchmarking.

Runs an agent for N games sequentially against the live API. Optionally
renders each game with GameVisualizer and exposes a live HTTP view. Writes
``results/<out>.json`` incrementally after each game, so progress survives
interruption and can be checked mid-run.

Example:
    uv run python -m src.run.evaluate \\
        --agent dblf --mode compete --games 25 \\
        --out phase5_dblf_compete --serve 8088

    # Watch at http://localhost:8088/
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

from src.api.client import DexterityAPIError, DexterityClient, RateLimited
from src.api.logging import GameLogger
from src.run.play_heuristic import AGENT_FACTORIES, _state_from_placed_boxes
from src.run.visualizer import GameVisualizer

# Safety buffer below the server's 50/day compete cap. The autonomous loop
# hits this guard and raises rather than silently exceeding the budget.
COMPETE_SOFT_CAP = 45
COMPETE_HARD_CAP = 50


def check_compete_budget(client: DexterityClient, n_games: int) -> None:
    """Raise RateLimited if ``n_games`` would breach the daily compete cap.

    Uses the server's authoritative ``games_today`` count rather than any
    local tally — avoids drift if other processes have run compete games.
    Called at the start of a compete run; per-game checking would add a
    round-trip per placement and isn't worth it.
    """
    info = client.my_games()
    games_today = info["summary"].get("games_today", 0)
    if games_today >= COMPETE_SOFT_CAP:
        raise RateLimited(
            f"compete soft cap reached ({games_today}/{COMPETE_HARD_CAP} used; "
            f"soft cap {COMPETE_SOFT_CAP}). Budget resets daily.",
            code="compete_soft_cap",
            status=429,
        )
    if games_today + n_games > COMPETE_HARD_CAP:
        headroom = COMPETE_HARD_CAP - games_today
        raise RateLimited(
            f"only {headroom} compete games left today ({games_today}/"
            f"{COMPETE_HARD_CAP} used); you asked for {n_games}.",
            code="compete_hard_cap",
            status=429,
        )


def iqm(values: list[float]) -> float:
    """Interquartile mean: mean of the middle 50% (drop floor(n/4) from each end).

    For n < 3 this returns the arithmetic mean — IQM is undefined for tiny
    samples but we want a sensible progress number mid-run.
    """
    if not values:
        return 0.0
    if len(values) < 3:
        return statistics.mean(values)
    n = len(values)
    sv = sorted(values)
    k = n // 4
    middle = sv[k: n - k] if n - 2 * k > 0 else sv
    return statistics.mean(middle)


def _save_incremental(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(state, indent=2))
    tmp.replace(path)


def run_one_game(
    client: DexterityClient,
    agent: Any,
    mode: str,
    visualizer: GameVisualizer | None,
    snapshot_every_override: int | None = None,
    max_placements: int | None = None,
) -> dict[str, Any]:
    """Run a single game end-to-end and return its summary dict."""
    start_resp = client.start(mode=mode)
    gid = start_resp["game_id"]
    agent_name = getattr(agent, "_name", type(agent).__name__)
    print(f"  game {gid} started, boxes_remaining={start_resp.get('boxes_remaining')}")

    with GameLogger.create(mode=mode, game_id=gid) as log:
        log.event("start", {**start_resp, "agent": agent_name})

        if visualizer is not None:
            visualizer.begin_game(
                game_id=gid,
                mode=mode,
                game_num=getattr(agent, "_game_num", None),
                total_games=getattr(agent, "_total_games", None),
            )

        placed_boxes: list[dict[str, Any]] = []
        current = start_resp.get("current_box")
        density = 0.0
        placed = 0
        termination = "completed"
        t0 = time.perf_counter()

        while current is not None:
            state = _state_from_placed_boxes(placed_boxes)
            action = agent(current, None, state)
            if action is None:
                log.event("stop_no_action", {"placed": placed})
                resp = client.stop(gid)
                log.event("stop_response", resp)
                density = float(resp.get("density") or density)
                termination = "player_stop"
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
                termination = f"api_error:{e.code or e.status}"
                break
            log.event("place_response", resp)

            placed_boxes = resp.get("placed_boxes") or placed_boxes
            density = float(resp.get("density") or 0.0)
            placed += 1

            if visualizer is not None:
                sim_state = _state_from_placed_boxes(placed_boxes)
                visualizer.refresh(sim_state, box_count=placed, density=density)

            if resp.get("game_status") != "in_progress":
                termination = resp.get("termination_reason") or "completed"
                break
            current = resp.get("current_box")
            if max_placements is not None and placed >= max_placements:
                log.event("stop_max_boxes", {"placed": placed})
                resp = client.stop(gid)
                log.event("stop_response", resp)
                termination = "player_stop"
                break

        wall = time.perf_counter() - t0

        if visualizer is not None:
            # One final, forced refresh so the last placement is definitely shown.
            sim_state = _state_from_placed_boxes(placed_boxes)
            visualizer.refresh(sim_state, box_count=placed, density=density, force=True)
            visualizer.end_game(final_density=density, termination=termination)

    return {
        "game_id": gid,
        "mode": mode,
        "agent": agent_name,
        "placed": placed,
        "density": density,
        "termination": termination,
        "wall_time_s": round(wall, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", choices=sorted(AGENT_FACTORIES), default="dblf")
    ap.add_argument("--mode", choices=["dev", "compete"], default="compete")
    ap.add_argument("--games", type=int, default=25)
    ap.add_argument("--out", default="phase5_dblf_compete",
                    help="results/<out>.json (no extension)")
    ap.add_argument("--serve", type=int, metavar="PORT",
                    help="start a live HTTP viewer on this port")
    ap.add_argument("--no-viz", action="store_true",
                    help="disable visualisation entirely (faster, smaller disk footprint)")
    ap.add_argument("--snapshot-every", type=int, default=3,
                    help="only refresh the figure every N placements (default 3)")
    ap.add_argument("--delay-between", type=float, default=3.0,
                    help="seconds to sleep between games (rate-limit padding)")
    ap.add_argument("--max-placements", type=int, default=None,
                    help="cap placements per game (testing; compete games shouldn't use this)")
    args = ap.parse_args()

    client = DexterityClient.from_env()
    stopped = client.stop_all_in_progress()
    if stopped:
        print(f"[setup] stopped {len(stopped)} in-progress games: {stopped}")

    # Compete budget guard — raises if we'd exceed 45/day (soft) or 50 (hard).
    if args.mode == "compete":
        try:
            check_compete_budget(client, args.games)
        except RateLimited as e:
            print(f"[setup] compete budget guard: {e}")
            raise

    visualizer = None
    if not args.no_viz:
        visualizer = GameVisualizer(
            save_dir="logs",
            snapshot_every=args.snapshot_every,
            http_port=args.serve,
        )

    out_path = Path("results") / f"{args.out}.json"
    state: dict[str, Any] = {
        "phase": "5" if args.mode == "compete" else "eval",
        "agent": args.agent,
        "mode": args.mode,
        "n_games_planned": args.games,
        "games": [],
        "running_mean": 0.0,
        "running_iqm": 0.0,
        "completed_count": 0,
        "unstable_count": 0,
        "player_stop_count": 0,
    }
    _save_incremental(out_path, state)

    print(
        f"[eval] agent={args.agent} mode={args.mode} games={args.games} "
        f"out={out_path} viz={'off' if args.no_viz else f'snap/{args.snapshot_every}'}"
        + (f" serve=:{args.serve}" if args.serve else "")
    )

    try:
        for i in range(1, args.games + 1):
            agent = AGENT_FACTORIES[args.agent]()
            # tag for the visualiser title bar
            agent._name = args.agent  # type: ignore[attr-defined]
            agent._game_num = i  # type: ignore[attr-defined]
            agent._total_games = args.games  # type: ignore[attr-defined]

            print(f"\n[{i}/{args.games}] starting {args.mode} game...")
            try:
                game = run_one_game(
                    client, agent, args.mode, visualizer,
                    max_placements=args.max_placements,
                )
            except DexterityAPIError as e:
                print(f"[{i}/{args.games}] API error: {e.code} (status {e.status}) — stopping eval")
                state.setdefault("aborted", {"game_index": i, "error": str(e), "code": e.code})
                break

            state["games"].append(game)
            densities = [g["density"] for g in state["games"]]
            state["running_mean"] = round(statistics.mean(densities), 4)
            state["running_iqm"] = round(iqm(densities), 4)
            if game["termination"] == "unstable":
                state["unstable_count"] += 1
            elif game["termination"] == "player_stop":
                state["player_stop_count"] += 1
            elif game["termination"] == "completed":
                state["completed_count"] += 1
            _save_incremental(out_path, state)

            print(
                f"[{i}/{args.games}] density={game['density']:.4f} "
                f"placed={game['placed']} term={game['termination']} "
                f"wall={game['wall_time_s']}s | "
                f"running mean={state['running_mean']:.4f} IQM={state['running_iqm']:.4f} "
                f"(C/S/U = {state['completed_count']}/{state['player_stop_count']}/{state['unstable_count']})"
            )

            if i < args.games and args.delay_between > 0:
                time.sleep(args.delay_between)
    finally:
        if visualizer is not None:
            visualizer.close()

    # Final summary
    densities = [g["density"] for g in state["games"]]
    state["summary"] = {
        "n": len(densities),
        "mean": round(statistics.mean(densities), 4) if densities else 0.0,
        "median": round(statistics.median(densities), 4) if densities else 0.0,
        "stdev": round(statistics.stdev(densities), 4) if len(densities) > 1 else 0.0,
        "min": round(min(densities), 4) if densities else 0.0,
        "max": round(max(densities), 4) if densities else 0.0,
        "iqm": round(iqm(densities), 4) if densities else 0.0,
        "completed": state["completed_count"],
        "unstable": state["unstable_count"],
        "player_stop": state["player_stop_count"],
    }
    _save_incremental(out_path, state)
    print(
        f"\n[eval] done. {state['summary']['n']} games, "
        f"IQM={state['summary']['iqm']} mean={state['summary']['mean']} "
        f"→ {out_path}"
    )


if __name__ == "__main__":
    main()
