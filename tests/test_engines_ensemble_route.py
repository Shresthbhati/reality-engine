from apps.api import routes_engines


def test_ensemble_runs_are_served_as_recorded_and_unreadable_ones_are_named(tmp_path, monkeypatch):
    (tmp_path / "a.json").write_text('{"status": "partial", "per_photo": [1], "failed_branches": {"m": "boom"}}', encoding="utf-8")
    (tmp_path / "b.json").write_text("{", encoding="utf-8")
    monkeypatch.setattr(routes_engines, "_ENSEMBLE_DIR", tmp_path)
    assert routes_engines.get_ensemble_runs() == {
        "runs": [{"run": "a", "status": "partial", "failed_branches": {"m": "boom"}}],
        "unreadable": ["b.json"],
    }
