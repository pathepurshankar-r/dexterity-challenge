"""Run a trained MaskablePPO policy against the live Dexterity API.

We reuse ``DexterityPackingEnv._build_obs`` unchanged so the policy sees
the exact same observation layout it saw during training — the only
difference vs training is where the next box comes from (API response
instead of ``EmpiricalBoxSampler``) and where the placement is applied
(API /place instead of ``apply_placement``).

State on our side is rebuilt each step by replaying the API's
``placed_boxes`` list through ``_state_from_placed_boxes`` — the same
function the heuristic agents use.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from sb3_contrib import MaskablePPO

from src.api.client import DexterityAPIError, DexterityClient
from src.api.logging import GameLogger
from src.rl.gopt_adapter.env import DexterityPackingEnv, EnvConfig
from src.run.play_heuristic import _state_from_placed_boxes
from src.sim.simulator import orientation_from_quat
from src.sim.stability import is_stable_strict


def _candidate_passes_strict(
    state,
    dims: list[float],
    candidate,
    support_min: float,
    overhang_max: float,
) -> tuple[bool, str, float | None]:
    """Run is_stable_strict against a specific (position, orientation) pair
    using the env-generated Candidate. Returns (is_stable, reason, support_frac)."""
    pos = candidate.position
    quat = list(candidate.orientation.quaternion)
    orient = orientation_from_quat(quat, snap_to_nearest=True)
    if orient is None:
        return False, "bad_quat", None
    wdx, wdy, wdz = orient.rotated_dims(tuple(dims))
    cx, cy, cz = pos
    x0 = cx - wdx / 2
    y0 = cy - wdy / 2
    x1 = cx + wdx / 2
    y1 = cy + wdy / 2
    z_base = cz - wdz / 2
    hm = state.heightmap
    try:
        sf = hm.support_fraction(x0, y0, x1, y1, z_base)
    except Exception:
        sf = None
    is_ok, reason = is_stable_strict(
        hm, x0, y0, x1, y1, z_base,
        support_min=support_min, overhang_max=overhang_max,
    )
    return is_ok, reason, sf


class _DummySampler:
    """env.reset() asks the sampler for an initial box_queue; we overwrite
    it every step with API-supplied boxes, so this placeholder never
    actually matters."""

    def sample_sequence(self, n: int, seed: int | None = None) -> list[dict]:
        return [{"id": f"_dummy_{i}", "dimensions": [0.5, 0.5, 0.5]} for i in range(n)]


@dataclass
class GameResult:
    game_id: str
    mode: str
    final_density: float
    boxes_placed: int
    game_status: str
    density_trace: list[float] = field(default_factory=list)
    n_boxes_trace: list[int] = field(default_factory=list)
    termination_reason: str | None = None
    error: str | None = None


def play_rl_game(
    policy: MaskablePPO,
    client: DexterityClient,
    mode: str = "dev",
    max_boxes: int | None = None,
    use_6_orientations: bool = True,
    deterministic: bool = True,
    enable_logger: bool = True,
    strict_filter: bool = False,
    support_min: float = 0.95,
    overhang_max: float = 0.10,
    strict_top_k: int = 16,
) -> GameResult:
    """Play one full API game with a loaded policy.

    If ``strict_filter=True``, before submitting each placement we check it
    against ``is_stable_strict`` using the given thresholds. If the policy's
    top pick fails, we iterate through the top-k actions (by logits) until
    we find one that passes. If all top-k fail we stop the game voluntarily.
    This avoids sending the server a placement we've already judged unstable.
    """
    n_ori = 6 if use_6_orientations else 2

    # Env is used purely for its obs-building machinery. Large sequence_length
    # is just headroom — we overwrite box_queue each step so we never exhaust it.
    env = DexterityPackingEnv(
        sampler=_DummySampler(),
        config=EnvConfig(sequence_length=2000),
        use_6_orientations=use_6_orientations,
    )
    env.reset()

    start = client.start(mode=mode)
    gid = start["game_id"]
    current = start.get("current_box")

    placed_boxes_api: list[dict] = []
    density_trace: list[float] = []
    n_boxes_trace: list[int] = []
    boxes_placed = 0
    final_density = 0.0
    game_status = "in_progress"
    termination_reason: str | None = None
    error: str | None = None

    log_ctx = GameLogger.create(mode=mode, game_id=gid) if enable_logger else None
    if log_ctx is not None:
        log_ctx.__enter__()
        log_ctx.event("start", {**start, "agent": "rl-ppo"})

    try:
        while current is not None:
            # Rebuild local state from API-settled placements
            state = _state_from_placed_boxes(placed_boxes_api)
            env.state = state
            env.current_idx = 0
            env.box_queue = [{"id": current["id"], "dimensions": current["dimensions"]}]
            env._last_candidates = env._gen_and_cap(current["dimensions"])

            # No candidates or no valid action → stop the game voluntarily
            if not env._last_candidates:
                termination_reason = "no_candidates"
                resp = client.stop(gid)
                if log_ctx:
                    log_ctx.event("stop_no_candidates", {"density": resp.get("density")})
                final_density = float(resp.get("density") or state.density)
                game_status = "stopped_by_agent"
                break

            obs = env._build_obs()
            masks = env.action_masks()
            if not masks.any():
                termination_reason = "no_valid_action"
                resp = client.stop(gid)
                final_density = float(resp.get("density") or state.density)
                game_status = "stopped_by_agent"
                break

            if not strict_filter:
                action, _ = policy.predict(obs, action_masks=masks, deterministic=deterministic)
                action = int(action)
                ems_idx, ori_idx = divmod(action, n_ori)
                cand = env._last_candidates[ems_idx]
                filter_info: dict[str, Any] = {"strict_filter": False}
            else:
                # Score every valid action, iterate top-k, pick first one
                # that passes is_stable_strict against the CURRENT state.
                import torch
                obs_tensor = {
                    k: torch.as_tensor(v, device=policy.device).unsqueeze(0)
                    for k, v in obs.items()
                }
                with torch.no_grad():
                    dist = policy.policy.get_distribution(obs_tensor, action_masks=masks)
                    logits = dist.distribution.logits.squeeze(0).cpu().numpy()
                ranked = np.argsort(-logits)
                cand = None
                ems_idx = ori_idx = -1
                tried: list[tuple[int, str, float | None]] = []
                for idx in ranked[: strict_top_k]:
                    idx = int(idx)
                    if not masks[idx]:
                        continue
                    e_idx, o_idx = divmod(idx, n_ori)
                    if e_idx >= len(env._last_candidates):
                        continue
                    c = env._last_candidates[e_idx]
                    ok, reason, sf = _candidate_passes_strict(
                        state, current["dimensions"], c,
                        support_min=support_min, overhang_max=overhang_max,
                    )
                    tried.append((idx, reason, sf))
                    if ok:
                        cand = c
                        ems_idx, ori_idx = e_idx, o_idx
                        break
                if cand is None:
                    # All top-k failed strict check — stop game voluntarily
                    termination_reason = "strict_filter_rejected_all"
                    resp = client.stop(gid)
                    if log_ctx:
                        log_ctx.event(
                            "stop_strict_filter", {
                                "density": resp.get("density"),
                                "top_k": strict_top_k,
                                "rejected": tried,
                            },
                        )
                    final_density = float(resp.get("density") or state.density)
                    game_status = "stopped_by_agent"
                    break
                filter_info = {
                    "strict_filter": True,
                    "support_min": support_min,
                    "picked_rank": next(i for i, (a, _, _) in enumerate(tried) if a == ems_idx * n_ori + ori_idx),
                    "n_rejected": sum(1 for _, r, _ in tried if r != "ok" and r != "floor"),
                }
            pos = list(cand.position)
            quat = list(cand.orientation.quaternion)

            if log_ctx:
                log_ctx.event(
                    "place_request",
                    {
                        "box_id": current["id"],
                        "position": pos,
                        "orientation_wxyz": quat,
                        "ems_idx": ems_idx,
                        "ori_idx": ori_idx,
                        **filter_info,
                    },
                )
            try:
                resp = client.place(gid, current["id"], pos, quat)
            except DexterityAPIError as e:
                error = str(e)
                termination_reason = "api_error"
                if log_ctx:
                    log_ctx.event("place_error", {"error": error, "code": e.code, "status": e.status})
                break
            except Exception as e:  # network/timeout
                error = str(e)
                termination_reason = "exception"
                if log_ctx:
                    log_ctx.event("place_error", {"error": error})
                break

            if log_ctx:
                log_ctx.event("place_response", resp)

            placed_boxes_api = resp.get("placed_boxes") or placed_boxes_api
            final_density = float(resp.get("density") or 0.0)
            boxes_placed = len(placed_boxes_api)
            density_trace.append(final_density)
            n_boxes_trace.append(boxes_placed)
            game_status = resp.get("game_status", "in_progress")
            termination_reason = resp.get("termination_reason")

            if game_status != "in_progress":
                break
            current = resp.get("current_box")

            if max_boxes is not None and boxes_placed >= max_boxes:
                resp = client.stop(gid)
                if log_ctx:
                    log_ctx.event("stop_max_boxes", {"placed": boxes_placed})
                final_density = float(resp.get("density") or final_density)
                game_status = "stopped_by_agent"
                termination_reason = "max_boxes"
                break
    finally:
        if log_ctx:
            log_ctx.__exit__(None, None, None)

    return GameResult(
        game_id=gid,
        mode=mode,
        final_density=final_density,
        boxes_placed=boxes_placed,
        game_status=game_status,
        density_trace=density_trace,
        n_boxes_trace=n_boxes_trace,
        termination_reason=termination_reason,
        error=error,
    )


def play_many_games(
    checkpoint_path: str | Path,
    n_games: int,
    mode: str = "dev",
    max_boxes: int | None = None,
    use_6_orientations: bool = True,
    deterministic: bool = True,
    verbose: bool = True,
    strict_filter: bool = False,
    support_min: float = 0.95,
    overhang_max: float = 0.10,
    strict_top_k: int = 16,
) -> list[GameResult]:
    """Convenience wrapper: load a checkpoint and play N games."""
    policy = MaskablePPO.load(str(checkpoint_path), device="cpu")
    client = DexterityClient.from_env()
    stopped = client.stop_all_in_progress()
    if stopped and verbose:
        print(f"[bridge] stopped {len(stopped)} in-progress games: {stopped}")

    results: list[GameResult] = []
    for i in range(n_games):
        r = play_rl_game(
            policy=policy,
            client=client,
            mode=mode,
            max_boxes=max_boxes,
            use_6_orientations=use_6_orientations,
            deterministic=deterministic,
            strict_filter=strict_filter,
            support_min=support_min,
            overhang_max=overhang_max,
            strict_top_k=strict_top_k,
        )
        results.append(r)
        if verbose:
            reason = r.termination_reason or "completed"
            err = f" err={r.error}" if r.error else ""
            flt = f" [strict≥{support_min}]" if strict_filter else ""
            print(
                f"[bridge]{flt} game {i + 1}/{n_games}: {r.game_id[:8]}... "
                f"density={r.final_density:.4f} boxes={r.boxes_placed} "
                f"status={r.game_status} reason={reason}{err}"
            )
    return results
