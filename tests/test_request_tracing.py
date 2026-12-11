"""Request-ID tracing: every response is traceable, including 500s.

Regression guard for the false claim in the old 500 handler ('Request ID
logged') when no request ID existed anywhere in the API.
"""
import logging
import re

import pytest
from fastapi.testclient import TestClient

from apps.api import main as main_mod

_HEX32 = re.compile(r"^[0-9a-f]{32}$")


@pytest.fixture()
def client():
    with TestClient(main_mod.app) as c:
        yield c


def test_health_response_carries_a_fresh_trace_id(client):
    r = client.get("/health")
    assert r.status_code == 200
    rid = r.headers.get("X-Request-ID", "")
    assert _HEX32.fullmatch(rid), rid


def test_each_request_gets_a_different_trace_id(client):
    a = client.get("/health").headers["X-Request-ID"]
    b = client.get("/health").headers["X-Request-ID"]
    assert a != b


def test_a_bounded_caller_id_is_propagated(client):
    r = client.get("/health", headers={"X-Request-ID": "trace-tenant-a-1"})
    assert r.headers["X-Request-ID"] == "trace-tenant-a-1"


@pytest.mark.parametrize("incoming", [
    "",
    "x" * 65,
    "bad id with spaces",
    "evil\r\nInjected: yes",
    "../path/with/slashes",
])
def test_untrusted_caller_ids_are_replaced_not_reflected(client, incoming):
    r = client.get("/health", headers={"X-Request-ID": incoming} if incoming else {})
    rid = r.headers["X-Request-ID"]
    assert _HEX32.fullmatch(rid), (incoming, rid)
    if incoming:
        assert incoming not in rid


def test_unhandled_exception_logs_the_request_id_and_returns_it(caplog):
    """A 500 must be traceable: the ID is in the log and in the response."""

    async def boom():
        raise RuntimeError("deliberate tracing failure")

    main_mod.app.add_api_route("/__request_tracing_boom", boom)
    try:
        with caplog.at_level(logging.ERROR, logger="reality.api"), TestClient(
            main_mod.app, raise_server_exceptions=False
        ) as c:
            r = c.get("/__request_tracing_boom", headers={"X-Request-ID": "trace-500-case"})
        assert r.status_code == 500
        assert r.headers["X-Request-ID"] == "trace-500-case"
        assert any("request_id=trace-500-case" in rec.message for rec in caplog.records)
    finally:
        main_mod.app.router.routes[:] = [
            route for route in main_mod.app.router.routes
            if getattr(route, "path", None) != "/__request_tracing_boom"
        ]
