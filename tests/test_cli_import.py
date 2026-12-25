"""`reality import`: the CLI hands a local path to the running API and reports the honest outcome (API stubbed)."""

from __future__ import annotations

from apps.cli import main as cli


def _api(monkeypatch, status):
    calls = []

    def fake(method, url, body=None, timeout=60.0):
        calls.append((method, url, body))
        if method == "POST":
            return {"world_id": "w1", "job_id": "j1", "imported_from": {"files": 3},
                    "rejected": [{"name": "bad.txt", "reason": "not an image"}]}
        return status
    monkeypatch.setattr(cli, "_http_json", fake)
    return calls


def test_import_without_wait_posts_the_resolved_path_and_returns_zero(monkeypatch, tmp_path, capsys):
    calls = _api(monkeypatch, {})
    assert cli.main(["import", str(tmp_path), "--api", "http://x:1/", "--name", "n"]) == 0
    method, url, body = calls[0]
    assert (method, url) == ("POST", "http://x:1/api/reconstructions/from-path")
    assert body["path"] == str(tmp_path.resolve()) and body["name"] == "n" and body["world_id"] is None
    out = capsys.readouterr()
    assert "3 file(s) -> world w1" in out.out and "bad.txt" in out.err


def test_import_wait_succeeds_only_when_a_model_exists(monkeypatch, tmp_path):
    ok = {"in_progress": False, "state": "READY", "state_label": "ready", "model": {"level_name": "L2"}}
    _api(monkeypatch, ok)
    assert cli.main(["import", str(tmp_path), "--wait"]) == 0
    _api(monkeypatch, {"in_progress": False, "state": "FAILED", "model": {}, "failure": {"message": "boom"}})
    assert cli.main(["import", str(tmp_path), "--wait"]) == 1


def test_import_reports_an_unreachable_api_as_exit_1(monkeypatch, tmp_path, capsys):
    def boom(*a, **k):
        raise RuntimeError("cannot reach the Reality Engine API")
    monkeypatch.setattr(cli, "_http_json", boom)
    assert cli.main(["import", str(tmp_path)]) == 1
    assert "import failed" in capsys.readouterr().err
