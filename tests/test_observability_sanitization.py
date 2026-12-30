"""Tests for log sanitization ensuring sensitive uploaded data never leaks."""

from __future__ import annotations

from engine.core.logging import sanitize_context
from apps.api.observability_service import get_dashboard_contract


def test_sanitization_redacts_filenames_and_paths():
    ctx = {
        "filename": "C:/Users/shres/secret/nude_photo.jpg",
        "artifact_uri": "sha256://deadbeefcafe",
        "path": "/tmp/uploads/patient_record.dcm",
        "message": "processing image",
    }
    out = sanitize_context(ctx)
    assert out["filename"].startswith("<redacted:")
    assert "secret" not in out["filename"]
    assert "nude_photo" not in out["filename"]
    assert out["artifact_uri"].startswith("<redacted:")
    assert "deadbeef" not in out["artifact_uri"]
    assert out["path"].startswith("<redacted:")
    assert out["message"] == "processing image"


def test_sanitization_redacts_user_identifiers():
    ctx = {
        "session_id": "sess_private_123",
        "evidence_id": "ev_private_456",
        "world_id": "world_private_789",
        "job_id": "job_private_000",
        "checksum": "a1b2c3d4e5f6",
        "email": "user@example.com",
        "full_name": "John Doe",
        "owner_id": "owner_abc",
        "user_id": "user_xyz",
        "public_field": "visible",
    }
    out = sanitize_context(ctx)
    for key in ("session_id", "evidence_id", "world_id", "job_id", "checksum",
                "email", "full_name", "owner_id", "user_id"):
        assert out[key].startswith("<redacted:"), f"{key} should be redacted"
    assert out["public_field"] == "visible"


def test_sanitization_redacts_tokens_and_secrets():
    ctx = {
        "token": "secret-token-value",
        "secret": "super-secret",
        "key": "private-key",
        "password": "hunter2",
        "normal": "safe",
    }
    out = sanitize_context(ctx)
    for key in ("token", "secret", "key", "password"):
        assert out[key].startswith("<redacted:"), f"{key} should be redacted"
    assert out["normal"] == "safe"


def test_sanitization_handles_nested_dicts():
    ctx = {"level1": {"level2": {"password": "pw", "safe": "ok"}}}
    out = sanitize_context(ctx)
    assert out["level1"]["level2"]["password"].startswith("<redacted:")
    assert out["level1"]["level2"]["safe"] == "ok"


def test_sanitization_handles_lists():
    ctx = {"files": ["/path/a.jpg", "/path/b.jpg"], "safe": "ok"}
    out = sanitize_context(ctx)
    assert all(v.startswith("<redacted:") for v in out["files"])
    assert out["safe"] == "ok"


def test_sanitization_none_returns_none():
    assert sanitize_context(None) is None


def test_dashboard_contract_declares_sanitization():
    contract = get_dashboard_contract()
    assert contract["sanitization"]["sensitive_keys_redacted"] is True
    patterns = contract["sanitization"]["redacted_patterns"]
    assert "filename" in patterns
    assert "path" in patterns
    assert "artifact_uri" in patterns
    assert "password" in patterns
    assert "token" in patterns
