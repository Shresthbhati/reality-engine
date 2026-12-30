"""Shared test fixtures for the whole ``tests`` tree.

Tier markers (declared here, registered in pyproject.toml):

* ``cpu``    — runs in every lane (default; no marker required)
* ``gpu``    — GPU lane only; requires ``cuda`` capability
* ``integration`` — integration/e2e lane; no hardware, but crosses real modules

A test is ``cpu`` by default. Mark it ``gpu`` or ``integration`` when it
needs that tier; the CI shard script and registry use these markers to
classify files.
"""

from __future__ import annotations

import pytest

from tests.fixtures.deterministic import (  # noqa: F401  re-exported for all test modules
    DETERMINISTIC_SEED,
    assert_allclose_deterministic,
    canonical_world,
    deterministic_camera_intrinsics,
    deterministic_point_cloud,
    fixed_camera_poses,
    seeded_rng,
)


@pytest.fixture(autouse=True)
def _gpu_lock_in_tmp_path(tmp_path, monkeypatch):
    """Every test takes the GPU lock in its own temp folder, never the machine's ``~/.reality_engine/gpu.lock``.

    A test that runs a GPU stage (even with a fake detector) would otherwise wait on, or be blocked by, a real run
    that holds the machine's lock. A test that needs a specific lock path can still monkeypatch ``LOCK`` itself.
    """
    from engine.core import gpu_lock

    monkeypatch.setattr(gpu_lock, "LOCK", tmp_path / "gpu.lock")


@pytest.fixture(autouse=True)
def _evidence_world_off_unless_a_test_asks(monkeypatch):
    """The stage is on by default and runs real models. A job test that is not about it switches it off."""
    monkeypatch.setenv("RE_EVIDENCE_WORLD", "0")


def pytest_configure(config):
    config.addinivalue_line("markers", "cpu: deterministic offline test (runs in every lane)")
    config.addinivalue_line("markers", "gpu: GPU lane test; requires the cuda capability")
    config.addinivalue_line("markers", "integration: integration/e2e test crossing real modules")


def pytest_collection_modifyitems(config, items):
    """Classify every collected test into exactly one tier.

    ``gpu`` / ``integration`` markers are honoured as declared; everything
    else is ``cpu``. A test may not carry both ``gpu`` and ``integration``
    (the tiers are mutually exclusive so the shard script never splits one
    file across lanes).
    """
    for item in items:
        marks = {m.name for m in item.iter_markers()}
        if "gpu" in marks and "integration" in marks:
            pytest.fail(
                f"{item.nodeid}: a test may not be both gpu and integration "
                "(tiers are mutually exclusive)"
            )


@pytest.fixture
def deterministic_seed():
    return DETERMINISTIC_SEED


@pytest.fixture
def rng():
    return seeded_rng()


@pytest.fixture
def camera_poses():
    return fixed_camera_poses()


@pytest.fixture
def world_fixture():
    return canonical_world()


@pytest.fixture
def point_cloud():
    return deterministic_point_cloud()
