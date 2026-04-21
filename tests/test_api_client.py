"""Unit tests for DexterityClient — all HTTP is mocked."""
from __future__ import annotations

import json

import pytest
import responses

from src.api.client import (
    DexterityAPIError,
    DexterityClient,
    GameNotFound,
    InvalidAPIKey,
    InvalidBoxId,
    RateLimited,
    ServerError,
    ValidationError,
)

BASE = "https://test.dexterity.local/challenge/api"


def _client(max_retries: int = 2) -> DexterityClient:
    return DexterityClient(api_key="test-key", base_url=BASE, max_retries=max_retries)


@responses.activate
def test_health_ok():
    responses.add(responses.GET, f"{BASE}/health", json={"status": "ok"})
    assert _client().health() == {"status": "ok"}


@responses.activate
def test_start_sends_api_key_in_body():
    responses.add(
        responses.POST,
        f"{BASE}/start",
        json={"game_id": "g1", "boxes_remaining": 10, "mode": "dev"},
    )
    _client().start(mode="dev")
    body = json.loads(responses.calls[0].request.body)
    assert body == {"api_key": "test-key", "mode": "dev"}


@responses.activate
def test_place_sends_expected_body():
    responses.add(
        responses.POST,
        f"{BASE}/place",
        json={
            "status": "ok",
            "placed_boxes": [],
            "current_box": None,
            "boxes_remaining": 0,
            "density": 0.42,
            "game_status": "completed",
            "termination_reason": None,
        },
    )
    resp = _client().place("g1", "b1", [1.0, 1.0, 0.5], [1, 0, 0, 0])
    assert resp["density"] == 0.42
    body = json.loads(responses.calls[0].request.body)
    assert body["game_id"] == "g1"
    assert body["box_id"] == "b1"
    assert body["position"] == [1.0, 1.0, 0.5]
    assert body["orientation_wxyz"] == [1, 0, 0, 0]


@responses.activate
def test_status_uses_path_param_and_api_key_query():
    responses.add(responses.GET, f"{BASE}/status/g1", json={"game_id": "g1"})
    _client().status("g1")
    assert "api_key=test-key" in responses.calls[0].request.url


@responses.activate
def test_stop_sends_api_key_in_body():
    responses.add(responses.POST, f"{BASE}/stop", json={"game_status": "completed"})
    _client().stop("g1")
    body = json.loads(responses.calls[0].request.body)
    assert body == {"game_id": "g1", "api_key": "test-key"}


@responses.activate
def test_my_games_filters_forwarded_as_query():
    responses.add(responses.GET, f"{BASE}/my-games", json={"games": [], "summary": {}})
    _client().my_games(mode="dev", status="in_progress")
    url = responses.calls[0].request.url
    assert "mode=dev" in url
    assert "status=in_progress" in url
    assert "api_key=test-key" in url


@pytest.mark.parametrize(
    "status,err,exc",
    [
        (400, "invalid_box_id", InvalidBoxId),
        (401, "invalid_api_key", InvalidAPIKey),
        (404, "invalid_game_id", GameNotFound),
        (429, "rate_limited", RateLimited),
    ],
)
@responses.activate
def test_error_envelope_raises_typed(status, err, exc):
    responses.add(
        responses.POST,
        f"{BASE}/start",
        json={"detail": {"error": err, "message": "nope"}},
        status=status,
    )
    with pytest.raises(exc) as ei:
        _client().start()
    assert ei.value.status == status
    assert ei.value.code == err
    assert "nope" in str(ei.value)


@responses.activate
def test_422_validation_list_envelope():
    responses.add(
        responses.POST,
        f"{BASE}/place",
        json={
            "detail": [
                {"type": "missing", "loc": ["body", "api_key"], "msg": "Field required"}
            ]
        },
        status=422,
    )
    with pytest.raises(ValidationError) as ei:
        _client().place("g1", "b1", [0, 0, 0], [1, 0, 0, 0])
    assert ei.value.code == "validation_error"
    assert "body.api_key" in str(ei.value)


@responses.activate
def test_5xx_exhausts_retries_and_raises(mocker):
    mocker.patch("src.api.client.time.sleep")
    for _ in range(3):  # max_retries=2 ⇒ 3 total attempts
        responses.add(responses.GET, f"{BASE}/health", json={}, status=503)
    with pytest.raises(ServerError):
        _client().health()
    assert len(responses.calls) == 3


@responses.activate
def test_5xx_then_success(mocker):
    mocker.patch("src.api.client.time.sleep")
    responses.add(responses.GET, f"{BASE}/health", json={}, status=502)
    responses.add(responses.GET, f"{BASE}/health", json={"status": "ok"})
    assert _client().health() == {"status": "ok"}


@responses.activate
def test_stop_all_in_progress_stops_each():
    responses.add(
        responses.GET,
        f"{BASE}/my-games",
        json={"games": [{"game_id": "a"}, {"game_id": "b"}], "summary": {}},
    )
    responses.add(responses.POST, f"{BASE}/stop", json={"ok": True})
    responses.add(responses.POST, f"{BASE}/stop", json={"ok": True})
    assert set(_client().stop_all_in_progress()) == {"a", "b"}


@responses.activate
def test_stop_all_in_progress_tolerates_individual_failures():
    responses.add(
        responses.GET,
        f"{BASE}/my-games",
        json={"games": [{"game_id": "a"}, {"game_id": "b"}], "summary": {}},
    )
    responses.add(
        responses.POST,
        f"{BASE}/stop",
        json={"error": "invalid_game_id", "message": "gone"},
        status=404,
    )
    responses.add(responses.POST, f"{BASE}/stop", json={"ok": True})
    stopped = _client(max_retries=0).stop_all_in_progress()
    assert stopped == ["b"]


def test_missing_api_key_raises():
    with pytest.raises(ValueError):
        DexterityClient(api_key="")


@responses.activate
def test_base_class_fallback_for_unknown_4xx():
    responses.add(
        responses.POST, f"{BASE}/start", json={"error": "weird", "message": "teapot"}, status=418
    )
    with pytest.raises(DexterityAPIError) as ei:
        _client(max_retries=0).start()
    assert ei.value.status == 418


@responses.activate
def test_409_duplicate_placement_raises_typed():
    from src.api.client import DuplicatePlacement

    responses.add(
        responses.POST,
        f"{BASE}/place",
        json={"detail": {"error": "duplicate_placement",
                         "message": "This box was already placed by a concurrent request."}},
        status=409,
    )
    with pytest.raises(DuplicatePlacement) as ei:
        _client().place("g1", "b1", [0, 0, 0], [1, 0, 0, 0])
    assert ei.value.code == "duplicate_placement"
    assert ei.value.status == 409


@responses.activate
def test_place_does_not_retry_on_5xx(mocker):
    """Place is non-idempotent — a retry would double-commit. Single attempt."""
    mocker.patch("src.api.client.time.sleep")
    responses.add(responses.POST, f"{BASE}/place", json={"detail": {}}, status=503)
    with pytest.raises(Exception):
        _client(max_retries=3).place("g1", "b1", [0, 0, 0], [1, 0, 0, 0])
    assert len(responses.calls) == 1  # no retries


@responses.activate
def test_place_does_not_retry_on_connection_error(mocker):
    import requests

    mocker.patch("src.api.client.time.sleep")
    responses.add(
        responses.POST,
        f"{BASE}/place",
        body=requests.ConnectionError("kaboom"),
    )
    with pytest.raises(Exception):
        _client(max_retries=3).place("g1", "b1", [0, 0, 0], [1, 0, 0, 0])
    assert len(responses.calls) == 1  # no retries


@responses.activate
def test_stop_does_not_retry():
    responses.add(responses.POST, f"{BASE}/stop", json={"detail": {}}, status=503)
    with pytest.raises(Exception):
        _client(max_retries=3).stop("g1")
    assert len(responses.calls) == 1


@responses.activate
def test_health_still_retries(mocker):
    """Idempotent GET stays retry-safe."""
    mocker.patch("src.api.client.time.sleep")
    responses.add(responses.GET, f"{BASE}/health", json={}, status=503)
    responses.add(responses.GET, f"{BASE}/health", json={"status": "ok"})
    assert _client(max_retries=2).health() == {"status": "ok"}
