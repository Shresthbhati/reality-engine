"""The upload endpoint refuses bad input and returns the generated mesh with its record (model stubbed)."""

import base64
import io

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from apps.api import routes_engines
from apps.api.auth import AuthContext, Role, get_auth_context
from engine.hardware import model_gate


def _client(role=Role.EDITOR):
    app = FastAPI()
    app.include_router(routes_engines.engines_router)
    app.dependency_overrides[get_auth_context] = lambda: AuthContext(user_id="u", tenant_id="t", role=role)
    return TestClient(app)


def _png() -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (8, 8), (10, 20, 30)).save(out, "PNG")
    return out.getvalue()


def _post(client, data, filename="chair.png"):
    return client.post("/api/engines/image-to-3d", files={"file": (filename, data, "image/png")})


def test_returns_the_mesh_and_its_record(monkeypatch):
    def fake(photo, mesh):
        mesh.write_bytes(b"glTF")
        return {"provenance": "generated", "source_image": str(photo)}

    monkeypatch.setattr(routes_engines.image_to_3d_triposr, "generate", fake)
    body = _post(_client(), _png()).json()
    assert base64.b64decode(body["glb_base64"]) == b"glTF"
    assert body["record"] == {"provenance": "generated", "source_image": "chair.png"}  # no server path


def test_refusals(monkeypatch):
    def refused(photo, mesh):
        raise model_gate.ModelNotAllowed("triposr is not allowed on this machine")

    monkeypatch.setattr(routes_engines.image_to_3d_triposr, "generate", refused)
    assert _post(_client(Role.VIEWER), _png()).status_code == 403
    assert _post(_client(), b"not a photo").status_code == 422
    assert _post(_client(), _png()).status_code == 409
    monkeypatch.setattr(routes_engines, "_MAX_PHOTO_BYTES", 4)
    assert _post(_client(), _png()).status_code == 413


def test_one_generation_at_a_time():
    with routes_engines._GENERATING:
        assert _post(_client(), _png()).status_code == 409


def test_internal_errors_are_not_shown(monkeypatch):
    class OutOfMemoryError(RuntimeError):
        pass

    for error, expected in ((RuntimeError("C:/secret/path"), "not set up"), (OutOfMemoryError("dump"), "Not enough memory")):
        def fail(photo, mesh, error=error):
            raise error

        monkeypatch.setattr(routes_engines.image_to_3d_triposr, "generate", fail)
        res = _post(_client(), _png())
        assert res.status_code == 503 and expected in res.json()["detail"]


def test_source_image_filename_is_sanitized(monkeypatch):
    def fake(photo, mesh):
        mesh.write_bytes(b"glTF")
        return {"provenance": "generated", "source_image": str(photo)}

    monkeypatch.setattr(routes_engines.image_to_3d_triposr, "generate", fake)
    for raw, expected in (
        ("../../secret/chair.png", "chair.png"),
        ("C:\\Users\\alice\\chair.png", "chair.png"),
        ("a" * 300, "a" * routes_engines._MAX_FILENAME_LEN),
    ):
        body = _post(_client(), _png(), filename=raw).json()
        assert body["record"]["source_image"] == expected

    # HTTP clients percent-encode raw control chars, so exercise the sanitizer directly too.
    assert routes_engines._sanitize_filename("chair\r\n.png\x00") == "chair.png"
    assert routes_engines._sanitize_filename("\x00\x1f") == "upload"
    assert routes_engines._sanitize_filename(None) == "upload"


def test_oversized_output_glb_is_refused(monkeypatch):
    def huge(photo, mesh):
        mesh.write_bytes(b"0123456789")
        return {"provenance": "generated"}

    monkeypatch.setattr(routes_engines.image_to_3d_triposr, "generate", huge)
    monkeypatch.setattr(routes_engines, "_MAX_OUTPUT_GLB_BYTES", 4)
    res = _post(_client(), _png())
    assert res.status_code == 413


def test_universal_reconstruct_requires_global_admin():
    unauth_app = FastAPI()
    unauth_app.include_router(routes_engines.engines_router)
    unauth_client = TestClient(unauth_app)
    res = unauth_client.post("/api/engines/universal-reconstruct", json={"sources": ["/etc/passwd"]})
    assert res.status_code in (401, 403)

    tenant_admin = _client(role=Role.ADMIN)
    res = tenant_admin.post("/api/engines/universal-reconstruct", json={"sources": ["/etc/passwd"]})
    assert res.status_code == 403
