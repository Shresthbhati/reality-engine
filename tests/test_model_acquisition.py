"""Reproducible torch.hub acquisition: cache first, pinned ref, bounded retries, honest errors, no substitution.

Everything runs against a fake hub object -- no torch import, no network.
"""

from __future__ import annotations

import urllib.error
from pathlib import Path

import pytest

from perception import model_acquisition as ma
from perception import model_registry


class FakeHub:
    """Records load calls and fails on demand; mirrors the torch.hub surface this module uses."""

    def __init__(self, hub_dir: Path, failures=()):
        self._dir = hub_dir
        self.calls: list[tuple[str, str, dict]] = []
        self._failures = list(failures)

    def get_dir(self) -> str:
        return str(self._dir)

    def load(self, repo_or_dir, model, *args, **kwargs):
        self.calls.append((repo_or_dir, model, kwargs))
        if self._failures:
            raise self._failures.pop(0)
        return f"loaded:{model}"


def _cached_repo(hub_dir: Path, dirname: str) -> Path:
    d = hub_dir / dirname
    d.mkdir(parents=True)
    (d / "hubconf.py").write_text("# fake hubconf\n", encoding="utf-8")
    return d


def test_cache_hit_loads_local_without_network(tmp_path):
    hub_dir = tmp_path / "hub"
    cached = _cached_repo(hub_dir, f"intel-isl_MiDaS_{ma.MIDAS_HUB_REF}")
    hub = FakeHub(hub_dir)
    model, acq = ma.acquire_hub_model(ma.MIDAS_HUB_REPO, "DPT_Hybrid", ref=ma.MIDAS_HUB_REF, hub=hub,
                                     pretrained=True)
    assert model == "loaded:DPT_Hybrid"
    assert acq.source == f"cache:intel-isl_MiDaS_{ma.MIDAS_HUB_REF}"
    assert acq.repo_dir == cached and acq.note == ""
    (repo_or_dir, _model, kwargs), = hub.calls
    assert repo_or_dir == str(cached) and kwargs == {"source": "local", "pretrained": True}, \
        "a cached repo is loaded locally: no ref resolution, no API call, no download"


def test_legacy_unpinned_cache_is_reused_and_recorded(tmp_path):
    hub_dir = tmp_path / "hub"
    _cached_repo(hub_dir, "intel-isl_MiDaS_master")
    hub = FakeHub(hub_dir)
    _, acq = ma.acquire_hub_model(ma.MIDAS_HUB_REPO, "DPT_Hybrid", ref=ma.MIDAS_HUB_REF, hub=hub)
    assert acq.source == "cache-legacy:intel-isl_MiDaS_master"
    assert "commit was not verified" in acq.note, "reusing an unpinned snapshot is recorded, never silent"
    assert hub.calls[0][2]["source"] == "local"


def test_pinned_commit_skips_the_github_api_validation(tmp_path):
    hub = FakeHub(tmp_path / "hub")
    _, acq = ma.acquire_hub_model(ma.MIDAS_HUB_REPO, "DPT_Hybrid", ref=ma.MIDAS_HUB_REF, hub=hub)
    repo_or_dir, _model, kwargs = hub.calls[0]
    assert repo_or_dir == f"intel-isl/MiDaS:{ma.MIDAS_HUB_REF}"
    assert kwargs["skip_validation"] is True, "an immutable commit ref needs no fork validation (the 403 source)"
    assert kwargs["trust_repo"] is True
    assert acq.source == f"downloaded:{ma.MIDAS_HUB_REF}"


def test_branch_ref_keeps_the_validation(tmp_path):
    hub = FakeHub(tmp_path / "hub")
    ma.acquire_hub_model(ma.MIDAS_HUB_REPO, "DPT_Hybrid", ref="master", hub=hub)
    assert hub.calls[0][2]["skip_validation"] is False


def test_no_ref_uses_the_plain_repo_and_keeps_validation(tmp_path):
    hub = FakeHub(tmp_path / "hub")
    ma.acquire_hub_model(ma.MIDAS_HUB_REPO, "DPT_Hybrid", hub=hub)
    assert hub.calls[0][0] == "intel-isl/MiDaS"
    assert hub.calls[0][2]["skip_validation"] is False


def test_transient_failure_is_retried_with_backoff(tmp_path):
    hub = FakeHub(tmp_path / "hub", failures=[urllib.error.URLError("temporary")])
    sleeps: list[float] = []
    model, _ = ma.acquire_hub_model(ma.MIDAS_HUB_REPO, "DPT_Hybrid", ref=ma.MIDAS_HUB_REF, hub=hub,
                                   retries=2, backoff_s=0.5, sleep=sleeps.append)
    assert model == "loaded:DPT_Hybrid" and len(hub.calls) == 2 and sleeps == [0.5]


def test_rate_limit_403_is_not_retried_and_names_the_remediation(tmp_path):
    err = urllib.error.HTTPError("https://api.github.com/repos/x", 403, "rate limit", None, None)
    hub = FakeHub(tmp_path / "hub", failures=[err, err, err])
    with pytest.raises(ma.ModelAcquisitionError, match="rate limit") as ei:
        ma.acquire_hub_model(ma.MIDAS_HUB_REPO, "DPT_Hybrid", ref=ma.MIDAS_HUB_REF, hub=hub, retries=2,
                             sleep=lambda s: None)
    assert len(hub.calls) == 1, "a 403 cannot heal in seconds: no retry"
    assert "GITHUB_TOKEN" in str(ei.value) and str(tmp_path / "hub") in str(ei.value)


def test_persistent_server_error_exhausts_bounded_retries(tmp_path):
    err = urllib.error.HTTPError("https://github.com/x", 503, "unavailable", None, None)
    hub = FakeHub(tmp_path / "hub", failures=[err, err, err])
    with pytest.raises(ma.ModelAcquisitionError, match="No fallback weights"):
        ma.acquire_hub_model(ma.MIDAS_HUB_REPO, "DPT_Hybrid", ref=ma.MIDAS_HUB_REF, hub=hub, retries=1,
                             sleep=lambda s: None)
    assert len(hub.calls) == 2, "retries are bounded (retries + 1 attempts)"


def test_non_transient_error_is_not_retried(tmp_path):
    hub = FakeHub(tmp_path / "hub", failures=[ValueError("bad hubconf")])
    with pytest.raises(ma.ModelAcquisitionError, match="bad hubconf"):
        ma.acquire_hub_model(ma.MIDAS_HUB_REPO, "DPT_Hybrid", ref=ma.MIDAS_HUB_REF, hub=hub, retries=3,
                             sleep=lambda s: None)
    assert len(hub.calls) == 1


# ---- declared-checksum verification -----------------------------------------------------------

@pytest.fixture()
def isolated_registry(monkeypatch, tmp_path):
    ckpt = tmp_path / "weights.pt"
    ckpt.write_bytes(b"pretend weights")
    import hashlib

    digest = hashlib.sha256(ckpt.read_bytes()).hexdigest()
    spec = model_registry.ModelSpec(name="fake_model", task="t", source="test", checkpoint=ckpt, sha256=digest)
    monkeypatch.setattr(model_registry, "_REGISTRY", {"fake_model": spec})
    return ckpt, digest


def test_declared_hash_is_verified(isolated_registry):
    _, digest = isolated_registry
    rec = ma.verify_declared_checkpoint("fake_model")
    assert rec["status"] == "verified" and rec["declared_sha256"] == digest


def test_hash_mismatch_is_a_hard_error(isolated_registry):
    ckpt, _ = isolated_registry
    ckpt.write_bytes(b"swapped weights")
    with pytest.raises(model_registry.CheckpointMismatch):
        ma.verify_declared_checkpoint("fake_model")


def test_missing_checkpoint_is_reported_not_invented(tmp_path):
    spec = model_registry.ModelSpec(name="absent_model", task="t", source="test",
                                    checkpoint=tmp_path / "nope.pt", sha256="0" * 64)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(model_registry, "_REGISTRY", {"absent_model": spec})
        rec = ma.verify_declared_checkpoint("absent_model")
    assert rec["status"] == "missing"


def test_no_declared_hash_says_unverified(monkeypatch, tmp_path):
    ckpt = tmp_path / "w.pt"
    ckpt.write_bytes(b"x")
    spec = model_registry.ModelSpec(name="nohash", task="t", source="test", checkpoint=ckpt)
    monkeypatch.setattr(model_registry, "_REGISTRY", {"nohash": spec})
    rec = ma.verify_declared_checkpoint("nohash")
    assert rec["status"] == "unverified_no_declared_hash" and rec["declared_sha256"] is None


def test_unknown_model_is_an_acquisition_error(monkeypatch):
    monkeypatch.setattr(model_registry, "_REGISTRY", {})
    with pytest.raises(ma.ModelAcquisitionError, match="not in the model registry"):
        ma.verify_declared_checkpoint("who")


def test_a_renamed_repository_fails_the_check_with_its_name():
    asked = []

    def fetch(url):
        asked.append(url)
        return 404 if "florence-community" in url else 200

    failed = ma.unresolved(fetch)
    assert list(failed) == ["florence2_base_hf"] and "HTTP 404" in failed["florence2_base_hf"]
    assert any(u.endswith("/revision/ee5bba1d82bb8749febdf90f45e84b687142ba03") for u in asked)


def test_every_registered_source_can_be_checked_and_offline_is_a_failure():
    assert all(ma.resolve_urls(s) is not None for s in model_registry.all_specs().values())

    def fetch(url):
        raise OSError("offline")

    assert "heuristic_depth_prior" not in ma.unresolved(fetch)  # in-repo code: nothing to resolve
    assert "midas_small" in ma.unresolved(fetch)
