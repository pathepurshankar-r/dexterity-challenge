"""REST client for the Dexterity Foresight packing challenge API.

Auth is passed as ``api_key`` inside the JSON body (POST) or as a query
parameter (GET). The client wraps ``requests.Session`` with 5xx retry
(exponential backoff) and maps error responses to typed exceptions.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any, ClassVar

import requests
from dotenv import load_dotenv

load_dotenv()

DEFAULT_BASE_URL = "https://dexterity.ai/challenge/api"
# 30 s timeout is deliberate. Compete-mode /place response time grows with
# per-game state; when the server is taking > 30 s to respond, physics is
# typically in the middle of a cascading settle that would have caused an
# `unstable` termination anyway. Bailing at 30 s and accepting the game as
# over locked in the pre-cascade density (~0.17-0.21); waiting 120 s let
# cascades complete and dropped density to ~0.12 with explicit unstable.
DEFAULT_TIMEOUT = 30.0
DEFAULT_RETRIES = 3
RETRY_STATUSES = {500, 502, 503, 504}


class DexterityAPIError(Exception):
    def __init__(self, message: str, code: str | None = None, status: int | None = None):
        super().__init__(message)
        self.code = code
        self.status = status


class InvalidAPIKey(DexterityAPIError):
    pass


class GameNotFound(DexterityAPIError):
    pass


class InvalidBoxId(DexterityAPIError):
    pass


class RateLimited(DexterityAPIError):
    pass


class ValidationError(DexterityAPIError):
    pass


class DuplicatePlacement(DexterityAPIError):
    """HTTP 409 — the server reports the same box was already placed. Seen in
    compete mode when a retry of a partially-committed /place reaches the
    server after the first attempt took effect. Never retry /place."""


class ServerError(DexterityAPIError):
    pass


_ERROR_MAP: dict[int, type[DexterityAPIError]] = {
    400: InvalidBoxId,
    401: InvalidAPIKey,
    404: GameNotFound,
    409: DuplicatePlacement,
    422: ValidationError,
    429: RateLimited,
}


@dataclass
class DexterityClient:
    api_key: str
    base_url: str = DEFAULT_BASE_URL
    timeout: float = DEFAULT_TIMEOUT
    max_retries: int = DEFAULT_RETRIES
    session: requests.Session = field(default=None)  # type: ignore[assignment]

    DEFAULT_BASE_URL: ClassVar[str] = DEFAULT_BASE_URL

    def __post_init__(self) -> None:
        if not self.api_key:
            raise ValueError("api_key must be provided (or set DEXTERITY_API_KEY in .env)")
        if self.session is None:
            self.session = requests.Session()

    @classmethod
    def from_env(cls, **overrides: Any) -> "DexterityClient":
        api_key = os.environ.get("DEXTERITY_API_KEY", "")
        base_url = os.environ.get("DEXTERITY_API_BASE", DEFAULT_BASE_URL)
        return cls(api_key=api_key, base_url=base_url, **overrides)

    # -------- HTTP core --------

    def _request(
        self,
        method: str,
        path: str,
        *,
        json: Any = None,
        params: Any = None,
        retry_safe: bool = True,
    ) -> dict:
        """Send one request with optional retries.

        ``retry_safe=True`` (default) retries on 5xx and network exceptions,
        appropriate for idempotent reads (GET /health, /my-games, /status).
        ``retry_safe=False`` makes a single attempt — use for /place and /stop,
        which are non-idempotent: a retry can double-commit, producing a 409
        duplicate_placement or silently stopping the wrong game.
        """
        url = f"{self.base_url.rstrip('/')}{path}"
        max_attempts = (self.max_retries + 1) if retry_safe else 1
        last_exc: Exception | None = None
        for attempt in range(max_attempts):
            try:
                resp = self.session.request(
                    method, url, json=json, params=params, timeout=self.timeout
                )
            except requests.RequestException as e:
                last_exc = e
                if attempt >= max_attempts - 1:
                    raise ServerError(
                        f"network error after {attempt + 1} attempts: {e}"
                    ) from e
                time.sleep(2**attempt)
                continue

            if resp.status_code in RETRY_STATUSES and attempt < max_attempts - 1:
                time.sleep(2**attempt)
                continue

            if 200 <= resp.status_code < 300:
                return resp.json() if resp.content else {}

            self._raise_for_status(resp)
        raise ServerError(f"exhausted retries: {last_exc}")

    @staticmethod
    def _raise_for_status(resp: requests.Response) -> None:
        try:
            body = resp.json()
        except ValueError:
            body = {}

        # The API wraps errors in a FastAPI-style envelope:
        #   4xx business errors: {"detail": {"error": "...", "message": "..."}}
        #   422 validation:      {"detail": [{"type": ..., "loc": ..., "msg": ...}, ...]}
        detail = body.get("detail") if isinstance(body, dict) else None
        if isinstance(detail, dict):
            code = detail.get("error")
            message = detail.get("message") or str(detail)
        elif isinstance(detail, list):
            code = "validation_error"
            message = "; ".join(
                f"{'.'.join(str(p) for p in d.get('loc', []))}: {d.get('msg', '')}"
                for d in detail
                if isinstance(d, dict)
            ) or str(detail)
        elif isinstance(body, dict):
            code = body.get("error")
            message = body.get("message") or resp.text or f"HTTP {resp.status_code}"
        else:
            code = None
            message = resp.text or f"HTTP {resp.status_code}"

        if resp.status_code in _ERROR_MAP:
            exc_type = _ERROR_MAP[resp.status_code]
        elif resp.status_code >= 500:
            exc_type = ServerError
        else:
            exc_type = DexterityAPIError
        raise exc_type(message, code=code, status=resp.status_code)

    # -------- Endpoints --------

    def health(self) -> dict:
        return self._request("GET", "/health")

    def start(self, mode: str = "compete") -> dict:
        return self._request("POST", "/start", json={"api_key": self.api_key, "mode": mode})

    def place(
        self,
        game_id: str,
        box_id: str,
        position: list[float],
        orientation_wxyz: list[float],
    ) -> dict:
        # Non-idempotent: retrying a partially-committed place produces a
        # 409 duplicate_placement. Single attempt, propagate the exception.
        return self._request(
            "POST",
            "/place",
            json={
                "game_id": game_id,
                "box_id": box_id,
                "position": list(position),
                "orientation_wxyz": list(orientation_wxyz),
                "api_key": self.api_key,
            },
            retry_safe=False,
        )

    def status(self, game_id: str) -> dict:
        return self._request("GET", f"/status/{game_id}", params={"api_key": self.api_key})

    def stop(self, game_id: str) -> dict:
        # Non-idempotent server-side (stopping a stopped game 404s); don't retry.
        return self._request(
            "POST",
            "/stop",
            json={"game_id": game_id, "api_key": self.api_key},
            retry_safe=False,
        )

    def my_games(self, mode: str | None = None, status: str | None = None) -> dict:
        params: dict[str, str] = {"api_key": self.api_key}
        if mode:
            params["mode"] = mode
        if status:
            params["status"] = status
        return self._request("GET", "/my-games", params=params)

    def stop_all_in_progress(self) -> list[str]:
        """Stop any in-progress games owned by this key. Returns stopped game_ids."""
        info = self.my_games(status="in_progress")
        stopped: list[str] = []
        for game in info.get("games", []) or []:
            gid = game.get("game_id")
            if not gid:
                continue
            try:
                self.stop(gid)
                stopped.append(gid)
            except DexterityAPIError:
                pass
        return stopped
