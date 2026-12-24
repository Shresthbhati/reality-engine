"""EN01: one lifecycle word per engine, computed from evidence only."""

import dataclasses
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from perception import model_registry as mr

ROOT = Path(__file__).resolve().parents[1]
ALL = ("test_run", "benchmark", "integration", "approval")


@pytest.fixture
def engine(tmp_path, monkeypatch):
    """A fake engine whose weights file matches its recorded hash, plus a writer for evidence records."""
    monkeypatch.setattr(mr, "_REGISTRY", dict(mr._REGISTRY))
    weights = tmp_path / "w.pth"
    weights.write_bytes(b"weights")
    sha = hashlib.sha256(b"weights").hexdigest()

    def make(license="MIT", checkpoint=weights, sha256=sha, records=()):
        mr.record_pretrained("fake", "t", "manual", checkpoint, sha256=sha256, license=license)
        for kind in records:
            body = {"model": "fake", "sha256": sha, "passed": True, "approved_by": "owner"}
            (tmp_path / "fake").mkdir(exist_ok=True)
            (tmp_path / "fake" / f"{kind}.json").write_text(json.dumps(body))
        return mr.lifecycle("fake", records_dir=tmp_path)

    make.dir = tmp_path
    return make


def test_states_follow_the_evidence(engine):
    assert mr.LIFECYCLE == ("discovered", "audited", "installed", "operational", "validated", "integrated", "approved")
    for n, expected in enumerate(("installed", "operational", "validated", "integrated", "approved")):
        assert engine(records=ALL[:n]).state == expected
    assert engine(records=ALL).missing == ""


@pytest.mark.parametrize("licence", ["", "  ", "undeclared", "unknown"])
def test_no_recorded_licence_is_discovered(engine, licence):
    assert engine(license=licence, records=ALL).state == "discovered"


def test_missing_evidence_stops_and_never_skips(engine):
    assert engine(records=("benchmark", "integration", "approval")).state == "installed"
    assert engine(checkpoint=engine.dir / "absent", records=ALL).state == "audited"
    assert engine(checkpoint=None, records=ALL).state == "audited"
    assert engine(sha256=None, records=ALL).state == "audited"
    assert engine(sha256="0" * 64, records=ALL).state == "audited"


def test_no_benchmark_file_means_not_validated(engine):
    got = engine(records=("test_run", "integration", "approval"))
    assert got.state == "operational"
    assert "benchmark.json" in got.missing


@pytest.mark.parametrize("body", [
    "not json", "[]", '{"model": "other"}', '{"model": "fake", "sha256": "stale", "passed": true}',
    '{"model": "fake", "passed": false}',
])
def test_a_record_that_does_not_prove_it_is_ignored(engine, body):
    (engine.dir / "fake").mkdir()
    (engine.dir / "fake" / "test_run.json").write_text(body)
    assert engine().state == "installed"


def test_non_commercial_weights_never_reach_the_default_path(engine):
    got = engine(license="CC-BY-NC-4.0", records=ALL)
    assert got.state == "validated"
    assert "licence" in got.missing
    for name, spec in mr.all_specs().items():
        if spec.status == "active" and name != "fake":
            mr.assert_production_licences([name])


def test_state_cannot_be_set_by_hand_and_no_engine_is_approved_today():
    assert not {"state", "lifecycle"} & {f.name for f in dataclasses.fields(mr.ModelSpec)}
    for name in mr.all_specs():
        assert mr.lifecycle(name).state in ("discovered", "audited", "installed"), name
    assert mr.lifecycle("no_such_engine").state == "discovered"


def test_weights_are_hashed_once_until_they_change(engine, monkeypatch):
    calls = []
    real = mr.verify_checkpoint
    monkeypatch.setattr(mr, "verify_checkpoint", lambda p, s: calls.append(p) or real(p, s))
    engine()
    engine()
    mr.get("fake").to_dict()
    assert len(calls) == 1
    (engine.dir / "w.pth").write_bytes(b"other weights")
    assert engine().state == "audited"
    assert len(calls) == 2


def test_computing_states_loads_no_torch_and_opens_no_socket():
    code = (
        "import socket, sys\n"
        "def no(*a, **k): raise AssertionError('network')\n"
        "socket.socket.connect = socket.getaddrinfo = no\n"
        "from perception import model_registry as mr\n"
        "mr.verify_checkpoint = lambda p, s: False\n"  # no hashing of real weights in a test
        "[mr.lifecycle(n) for n in mr.all_specs()]\n"
        "assert not {'torch', 'transformers'} & set(sys.modules)\n"
    )
    run = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr


def test_the_other_lists_show_the_same_word():
    from engine.multiengine.catalogue import get_catalogue
    from engine.technologies.catalog import ALL_50_TECHNOLOGIES
    from reconstruction.backend.registry import DEFAULT_REGISTRY

    slot = get_catalogue().get("det-05").to_dict()  # Mask R-CNN: matched by name, no sha256 recorded
    assert slot["lifecycle"] == "audited"
    assert get_catalogue().get("seg-10").to_dict()["lifecycle"] == "discovered"  # not in the one list
    assert {t.lifecycle for t in ALL_50_TECHNOLOGIES} <= set(mr.LIFECYCLE)
    # reconstruction may not import perception, so its backends are looked up by name.
    assert {mr.lifecycle(b.name).state for b in DEFAULT_REGISTRY} == {"discovered"}
