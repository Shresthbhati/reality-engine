"""The ONE integration test: the real spatial-lane solver satisfies the injected AlignmentSolver Protocol."""

from __future__ import annotations

import numpy as np
import pytest

from adoption.registration.evidence import STATUS_MEASURED, measure_pair
from registration.cross_session import align_session
from tests.adoption_registration_scene import apply, cloud, mat, room, rot


def test_real_align_session_result_shape_and_recovery():
    r, t = rot(0.4, 0.0), np.array([0.8, -0.5, 0.2])
    a, b = room(1, 6000), room(2, 6000)
    truth = mat(r, t)
    m = measure_pair(cloud("s1", "v1", a), cloud("s2", "v2", apply(b, truth)), align_session)
    assert m.status == STATUS_MEASURED, m.status_reason
    assert m.solver.status == "accepted" and m.solver.method in {"icp", "identity_verified"}
    recovered = np.asarray(m.transform)
    assert recovered[:3, :3] == pytest.approx(truth[:3, :3], abs=0.05)
    assert recovered[:3, 3] == pytest.approx(truth[:3, 3], abs=0.15)
    assert m.overlap.ratio > 0.9
    assert m.to_registration_evidence().confidence() is None  # no feature-matching figure exists yet
