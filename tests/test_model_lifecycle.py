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
RUN = {"artifact": "tests/test_model_lifecycle.py", "cites": "one lifecycle word per engine"}


@pytest.fixture
def engine(tmp_path, monkeypatch):
    """A fake engine whose weights file matches its recorded hash, plus a writer for evidence records."""
    monkeypatch.setattr(mr, "_REGISTRY", dict(mr._REGISTRY))
    weights = tmp_path / "w.pth"
    weights.write_bytes(b"weights")
    sha = hashlib.sha256(b"weights").hexdigest()

    def make(license="MIT", checkpoint=weights, sha256=sha, records=(), source="manual", status="active", **body):
        mr.record_pretrained("fake", "t", source, checkpoint, sha256=sha256, license=license, status=status)
        for kind in records:
            record = {"model": "fake", "identity": sha256 or source, "passed": True, **RUN, **body}
            (tmp_path / "fake").mkdir(exist_ok=True)
            (tmp_path / "fake" / f"{kind}.json").write_text(json.dumps(record))
        return mr.lifecycle("fake", records_dir=tmp_path)

    make.dir = tmp_path
    return make


def test_states_follow_the_evidence(engine):
    assert engine(status="candidate", checkpoint=engine.dir / "absent").state == "EVALUATED"
    assert engine(checkpoint=engine.dir / "absent").state == "APPROVED"
    assert engine().state == "INTEGRATING"
    assert engine(records=("integration",)).state == "INTEGRATED"
    assert engine(records=("test_run",)).state == "VALIDATING"
    got = engine(records=("inference",))
    assert (got.state, got.missing) == ("ACTIVE", "")
    assert engine(records=("inference",), status="deprecated").state == "DEPRECATED"
    assert engine(records=("inference",), passed=False).state == "FAILED"


@pytest.mark.parametrize("licence", ["", "  ", "undeclared", "unknown"])
def test_no_recorded_licence_is_discovered(engine, licence):
    assert engine(license=licence, records=("inference",)).state == "DISCOVERED"


def test_a_missing_or_wrong_checkpoint_is_never_active(engine):
    absent = engine.dir / "absent"
    assert engine(checkpoint=absent, records=("inference",)).state == "UNAVAILABLE"
    assert engine(checkpoint=None, records=("inference",)).state == "UNAVAILABLE"
    assert engine(sha256="0" * 64, records=("inference",)).state == "FAILED"
    # a Hugging Face id that never downloaded has no snapshot; neither has another revision
    hf = engine.dir / "hf"
    (hf / "snapshots" / "other").mkdir(parents=True)
    (hf / "snapshots" / "other" / "config.json").write_text("{}")
    source = "huggingface:org/name@abc"
    assert engine(checkpoint=hf, sha256=None, source=source, records=("inference",)).state == "UNAVAILABLE"


@pytest.mark.parametrize("body", [
    {"model": "other"}, {"identity": "stale"}, {"artifact": "no/such/file.json"}, {"artifact": ""},
    {"cites": ""}, {"cites": "no such " + "string"}, {"artifact": "../outside"},
])
def test_an_inference_record_that_does_not_prove_it_is_ignored(engine, body):
    assert engine(records=("inference",), **body).state == "INTEGRATING"


def test_non_commercial_weights_are_blocked(engine):
    got = engine(license="CC-BY-NC-4.0", records=("inference",))
    assert got.state == "BLOCKED"
    assert "licence" in got.missing
    for name, spec in mr.all_specs().items():
        if spec.status == "active" and name != "fake":
            mr.assert_production_licences([name])


def test_committed_evidence_is_valid_and_nothing_else_can_be_active():
    assert not {"state", "lifecycle"} & {f.name for f in dataclasses.fields(mr.ModelSpec)}
    recorded = {p.parent.name for p in mr.EVIDENCE_DIR.glob("*/inference.json")}
    states = {name: mr.lifecycle(name).state for name in mr.all_specs()}
    assert {n for n, s in states.items() if s in ("ACTIVE", "UNAVAILABLE")} == recorded  # which of the two is per machine
    assert states["depth_anything_v2"] != "ACTIVE"
    assert set(states.values()) <= set(mr.LIFECYCLE)
    assert mr.lifecycle("no_such_engine").state == "DISCOVERED"


def test_weights_are_hashed_once_until_they_change(engine, monkeypatch):
    calls = []
    real = mr.verify_checkpoint
    monkeypatch.setattr(mr, "verify_checkpoint", lambda p, s: calls.append(p) or real(p, s))
    engine()
    engine()
    mr.get("fake").to_dict()
    assert len(calls) == 1
    (engine.dir / "w.pth").write_bytes(b"other weights")
    assert engine().state == "FAILED"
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

    slot = get_catalogue().get("det-05").to_dict()  # Mask R-CNN: matched by checkpoint name
    assert slot["lifecycle"] in ("ACTIVE", "UNAVAILABLE")
    assert get_catalogue().get("seg-10").to_dict()["lifecycle"] == "DISCOVERED"  # not in the one list
    assert {t.lifecycle for t in ALL_50_TECHNOLOGIES} <= set(mr.LIFECYCLE)
    # reconstruction may not import perception, so its backends are looked up by name.
    assert {mr.lifecycle(b.name).state for b in DEFAULT_REGISTRY} == {"DISCOVERED"}
