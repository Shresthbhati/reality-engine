"""CT03: error replies carry a fixed `code` and the `request_id`; `detail` is unchanged."""

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from apps.api import main as main_mod

PREFIX = "/__ct03"


def _boom():
    raise RuntimeError("secret internals")


def _http(status: int):
    def endpoint():
        raise HTTPException(status_code=status, detail=f"status {status} detail", headers={"X-Probe": "kept"})

    return endpoint


def _needs_int(n: int):
    return {"n": n}


@pytest.fixture
def client():
    app = main_mod.app
    before = len(app.router.routes)
    for status in (404, 409, 413):
        app.add_api_route(f"{PREFIX}/{status}", _http(status), methods=["GET"])
    app.add_api_route(f"{PREFIX}/500", _boom, methods=["GET"])
    app.add_api_route(f"{PREFIX}/int", _needs_int, methods=["GET"])
    try:
        yield TestClient(app, raise_server_exceptions=False)
    finally:
        app.router.routes[:] = app.router.routes[:before]


@pytest.mark.parametrize(
    "path, status, code",
    [
        (f"{PREFIX}/404", 404, "not_found"),
        (f"{PREFIX}/409", 409, "conflict"),
        (f"{PREFIX}/413", 413, "too_large"),
    ],
)
def test_http_errors_carry_code_and_request_id(client, path, status, code):
    res = client.get(path, headers={"X-Request-ID": "req-abc.1"})
    assert res.status_code == status
    body = res.json()
    assert body["detail"] == f"status {status} detail"
    assert body["code"] == code
    assert body["request_id"] == "req-abc.1" == res.headers["X-Request-ID"]
    assert res.headers["X-Probe"] == "kept"


def test_422_carries_invalid_input_code_and_unchanged_detail(client):
    res = client.get(f"{PREFIX}/int", params={"n": "abc"})
    assert res.status_code == 422
    body = res.json()
    assert isinstance(body["detail"], list)
    assert body["detail"][0]["loc"] == ["query", "n"]
    assert body["code"] == "invalid_input"
    assert body["request_id"] == res.headers["X-Request-ID"]


def test_unhandled_500_carries_internal_code_and_keeps_header(client):
    res = client.get(f"{PREFIX}/500")
    assert res.status_code == 500
    body = res.json()
    assert body["detail"] == "An internal server error occurred. Request ID logged."
    assert body["code"] == "internal"
    assert body["request_id"] == res.headers["X-Request-ID"]
    assert "secret internals" not in res.text


def test_unknown_route_404_has_code(client):
    res = client.get(f"{PREFIX}/does-not-exist")
    assert res.status_code == 404
    assert res.json()["code"] == "not_found"
    assert res.json()["request_id"] == res.headers["X-Request-ID"]
