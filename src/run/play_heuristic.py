"""Phase 1 naive agent — proves the /start → /place → /stop loop works end to end.

Places every box flat on the floor in a left-to-right row, bumping to a new row
when the current row fills across the truck width. No rotation, no packing
logic. Expect 3–8 % density — that's fine, the point is plumbing.
"""
from __future__ import annotations

import argparse

from src.api.client import DexterityAPIError, DexterityClient
from src.api.logging import GameLogger

TRUCK_DEPTH = 2.0
TRUCK_WIDTH = 2.6
TRUCK_HEIGHT = 2.75
IDENTITY_QUAT = [1.0, 0.0, 0.0, 0.0]


def naive_floor_position(
    dims: list[float], cursor: tuple[float, float, float]
) -> tuple[list[float] | None, tuple[float, float, float]]:
    """Return (center_position, new_cursor) or (None, cursor) if box won't fit."""
    length, width, height = dims
    x, y, row_max_length = cursor
    if y + width > TRUCK_WIDTH:
        x = x + row_max_length
        y = 0.0
        row_max_length = 0.0
    if x + length > TRUCK_DEPTH:
        return None, cursor
    center = [x + length / 2.0, y + width / 2.0, height / 2.0]
    new_cursor = (x, y + width, max(row_max_length, length))
    return center, new_cursor


def run(mode: str = "dev", max_boxes: int | None = None) -> float:
    client = DexterityClient.from_env()
    stopped = client.stop_all_in_progress()
    if stopped:
        print(f"stopped {len(stopped)} in-progress games: {stopped}")

    start_resp = client.start(mode=mode)
    gid = start_resp["game_id"]
    print(
        f"game {gid} started, mode={mode}, "
        f"boxes_remaining={start_resp.get('boxes_remaining')}"
    )

    with GameLogger.create(mode=mode, game_id=gid) as log:
        log.event("start", start_resp)
        cursor = (0.0, 0.0, 0.0)
        current = start_resp.get("current_box")
        density = 0.0
        placed = 0

        while current is not None:
            pos, new_cursor = naive_floor_position(current["dimensions"], cursor)
            if pos is None:
                log.event("stop_no_fit", {"cursor": cursor, "box": current})
                resp = client.stop(gid)
                log.event("stop_response", resp)
                break
            log.event(
                "place_request",
                {"box_id": current["id"], "position": pos, "orientation_wxyz": IDENTITY_QUAT},
            )
            try:
                resp = client.place(gid, current["id"], pos, IDENTITY_QUAT)
            except DexterityAPIError as e:
                log.event("place_error", {"error": str(e), "code": e.code, "status": e.status})
                raise
            log.event("place_response", resp)
            density = float(resp.get("density", 0.0) or 0.0)
            placed += 1
            cursor = new_cursor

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
    ap = argparse.ArgumentParser(description="Naive heuristic runner (Phase 1 smoke agent)")
    ap.add_argument("--mode", choices=["dev", "compete"], default="dev")
    ap.add_argument("--max-boxes", type=int, default=None)
    args = ap.parse_args()
    run(mode=args.mode, max_boxes=args.max_boxes)


if __name__ == "__main__":
    main()
