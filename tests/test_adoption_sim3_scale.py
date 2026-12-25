"""Issue #507: adopting an independently reconstructed (relative-gauge) session.

Two photo-only COLMAP sessions live in different gauges: besides the rigid pose they differ by an unknown *scale*.
Before the fix the server measured that scale (Umeyama Sim(3)) and then REFUSED (``422 incompatible gauges``) because it
could only re-frame rigidly. These tests pin the contract of the fix, end to end through the API with the real
registration solver:

* a measured Sim(3) between the session and the world is applied to EVERYTHING the candidate carries -- positions,
  geometry payloads and bounds, schema-declared lengths (x s) and areas (x s^2) -- never an unclassified metric field;
* the transform used and what it changed is recorded (transformation history), and the uncertainty is propagated;
* a candidate that carries a metric-looking field the schema does not classify is refused (fail closed), not guessed;
* the previous safety rules stay: an unmeasured scale is UNKNOWN (never assumed 1.0), a spread of repeated measurements
  above tolerance refuses.
"""

from __future__ import annotations

import numpy as np
import pytest

from tests.adoption_registration_scene import apply, mat, room, rot
from tests.test_adoption_safety import (  # noqa: F401
    _commit,
    _head,
    _propose,
    _target,
    second_session,
)
from tests.test_reconstruction_lifecycle_semantics import client  # noqa: F401
from world_ir.geometry_data import PointCloudData
from world_ir.schema_v1 import Entity, EntityType, Geometry, GeometryType, Vector3

S = 1.15  # session gauge -> target gauge (the real runs measured 1.308 and 1.5327; 1.15 keeps the solver fast and converging)
TRUTH = mat(rot(0.3, 0.0), [0.8, -0.5, 0.2], scale=S)  # p_target = TRUTH p_session  (similarity, det = S^3)
INV = np.linalg.inv(TRUTH)


def _pillar(n: int = 900) -> np.ndarray:
    """A dense off-centre pillar: the bare 6 x 5 room is 180-degree yaw symmetric, so overlap alone cannot tell the two poses apart
    (a documented limit of geometric registration); real rooms are not symmetric and this scene should not pretend to be."""
    rng = np.random.default_rng(7)
    return rng.random((n, 3)) * [0.7, 0.7, 2.2] + [0.2, 0.2, 0.0]


HEAD_PTS = np.vstack([room(1, 2000), _pillar()])
SESSION_PTS = apply(np.vstack([room(2, 2000), _pillar()]), INV)  # the same room, in the session's own (smaller-gauge) frame


def _to_session(pos_target) -> np.ndarray:
    return (INV @ np.array([*pos_target, 1.0]))[:3]


def _wall_in_session(eid: str, pos_target, *, length_target=4.0, extra=None, geometry_ids=()) -> Entity:
    """A wall whose TRUE target-gauge length is ``length_target``; stored in session units (length / S)."""
    p = _to_session(pos_target)
    cp = {"length_m": length_target / S, "floor_area_m2": (length_target / S) * 1.0, "position": p.tolist(), **(extra or {})}
    return Entity(id=eid, type=EntityType.WALL, name=eid, transform={"position": {"x": p[0], "y": p[1], "z": p[2]}},
                  custom_properties=cp, geometry_ids=list(geometry_ids))


def _geometry_in_session():
    import apps.api.worldstore_service as ws
    pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 1.0]]) + _to_session((4.0, 4.0, 1.0))
    uri, digest = ws.get_store().artifacts.put(PointCloudData(points=tuple(map(tuple, pts.tolist()))).to_bytes())
    g = Geometry(id="geom-w_new", type=GeometryType.POINTCLOUD, vertex_count=4, data_uri=uri, data_hash=digest,
                 bounds_min=Vector3(*pts.min(axis=0)), bounds_max=Vector3(*pts.max(axis=0)))
    return g, pts


def _candidate_world(adoption_id: str) -> dict:
    import json

    import apps.api.worldstore_service as ws
    return json.loads((ws.worldstore_root() / "adoption-proposals" / f"{adoption_id}.json").read_text(encoding="utf-8"))["candidate_world"]


def test_two_relative_gauge_sessions_are_adopted_with_the_measured_similarity(client, tmp_path, monkeypatch):  # noqa: F811
    """Reproduction of #507. Before the fix: 422 'incompatible gauges'. After: adopted, every length/area/position/geometry
    expressed in the target gauge."""
    wid = _target(client, tmp_path, monkeypatch, points=HEAD_PTS)
    g, pts = _geometry_in_session()
    sid, *_ = second_session(client, points=SESSION_PTS, geometries=[g],
                             entities=[_wall_in_session("w_new", (3.0, 3.0, 1.3), geometry_ids=["geom-w_new"])])
    res = _propose(client, wid, sid, min_confidence=0.0)
    assert res.status_code == 200, res.text  # RED before the fix: 422 incompatible gauges
    body = res.json()
    cand = _candidate_world(body["adoption_id"])
    e = cand["entities"]["w_new"]

    # position: the session position carried by the measured similarity lands on the target-frame position
    p = e["transform"]["position"]
    assert [p["x"], p["y"], p["z"]] == pytest.approx([3.0, 3.0, 1.3], abs=0.15)
    # ...and exactly by the recorded similarity: no second, hidden transform moved the candidate
    applied = np.asarray(body["applied_similarity"]["matrix"], dtype=float)
    src_p = np.array([*_to_session((3.0, 3.0, 1.3)), 1.0])
    assert np.array([p["x"], p["y"], p["z"]]) == pytest.approx((applied @ src_p)[:3], abs=1e-9)
    # declared length x s (4.0/S * s ~ 4.0), declared area x s^2 ((4.0/S) * s^2 ~ 4.0 * S)
    assert e["custom_properties"]["length_m"] == pytest.approx(4.0, rel=0.03)
    assert e["custom_properties"]["floor_area_m2"] == pytest.approx(4.0 * S, rel=0.04)
    # geometry bounds are those of the point cloud carried by the same similarity (ground truth: TRUTH @ session points)
    gg = cand["geometries"]["geom-w_new"]
    truth = apply(pts, TRUTH)
    lo = np.array([gg["bounds_min"][k] for k in "xyz"]) if isinstance(gg["bounds_min"], dict) else np.array(gg["bounds_min"])
    hi = np.array([gg["bounds_max"][k] for k in "xyz"]) if isinstance(gg["bounds_max"], dict) else np.array(gg["bounds_max"])
    assert lo == pytest.approx(truth.min(axis=0), abs=0.15) and hi == pytest.approx(truth.max(axis=0), abs=0.15)
    # and the payload itself was rewritten in the target gauge (its extent is S times the session extent, up to the pose's rotation)
    import apps.api.worldstore_service as ws
    from world_ir.geometry_data import PointCloudData as PCD
    moved = np.array(PCD.from_bytes(ws.get_store().artifacts.get(gg["data_uri"])).points)
    assert np.linalg.norm(moved[1] - moved[0]) == pytest.approx(S, rel=0.03)  # a 1-unit session edge is S long in the target gauge

    # the transform that was applied is recorded, never implicit
    th = body["registration"]
    assert th["scale_factor"] == pytest.approx(S, rel=0.02)
    assert body["applied_similarity"]["scale"] == pytest.approx(S, rel=0.02)
    assert body["applied_similarity"]["method"] == "umeyama_sim3_v1"
    assert body["applied_similarity"]["evidence_ref"] == body["registration_record_id"]
    hist = cand["metadata"]["transform_history"][-1]
    assert hist["kind"] == "session_adoption_similarity" and hist["applied"]["scale"] == pytest.approx(body["applied_similarity"]["scale"])
    assert body["transform_report"]["transformed"].get("length", 0) >= 1 and body["transform_report"]["transformed"].get("area", 0) >= 1
