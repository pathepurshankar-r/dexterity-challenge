"""Live integration test — hits the real /health endpoint. Skipped if no key.

This is the only test that touches the network; it consumes no game budget.
"""
from __future__ import annotations

import os

import pytest

from src.api.client import DexterityClient


def test_health_live():
    if not os.environ.get("DEXTERITY_API_KEY"):
        pytest.skip("DEXTERITY_API_KEY not set")
    client = DexterityClient.from_env()
    resp = client.health()
    assert resp.get("status") == "ok"
