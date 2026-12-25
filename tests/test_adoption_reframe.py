"""Orientation-aware re-framing of an adoption candidate (apps.api.adoption_registration.reframe_candidate).

Exact where the representation is unambiguous (yaw about +Y, explicit w/x/y/z quaternion, direction/point fields of
custom_properties); refused (409) where the data cannot say how to rotate it (bare 4-element rotation lists, unknown
orientation fields, 2D plan fields, non-Y-up candidates, a general rotation applied to a yaw-only representation).
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from fastapi import HTTPException
from scipy.spatial.transform import Rotation

from apps.api.adoption_registration import reframe_candidate
from tests.test_adoption_safety import _propose, _target, _wall, second_session
from tests.test_reconstruction_lifecycle_semantics import client  # noqa: F401
from world_ir.schema_v1 import Entity, EntityType
from world_ir.world_v1 import WorldIR


def _m(rot: Rotation, t=(0.0, 0.0, 0.0)) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = rot.as_matrix(), t
    return m


def _cand(transform=None, cp=None, *, up=None) -> WorldIR:
    w = WorldIR(id="c")
    if up is not None:
        w.metadata["compiled_from"] = {"up": up}
    w.entities["e"] = Entity(id="e", type=EntityType.WALL, name="e", transform={"position": {"x": 1.0, "y": 0.0, "z": 0.0}, **(transform or {})},
                             custom_properties=dict(cp or {}))
    return w


def _refuses(cand: WorldIR, m: np.ndarray) -> None:
    with pytest.raises(HTTPException) as exc:
        reframe_candidate(cand, m, artifacts=None)
    assert exc.value.status_code == 409 and "cannot re-express" in exc.value.detail


def test_yaw_vector_and_yaw_properties_compose_exactly_under_a_rotation_about_up():
    th = 0.5
    m = _m(Rotation.from_euler("y", th), (1.0, 2.0, 3.0))
    e = reframe_candidate(_cand({"rotation": [0.0, 0.2, 0.0]}, {"yaw_rad": 0.2, "yaw_deg": math.degrees(0.2)}), m, None).entities["e"]
    assert e.transform["rotation"] == pytest.approx([0.0, 0.2 + th, 0.0])
    assert e.custom_properties["yaw_rad"] == pytest.approx(0.2 + th)
    assert e.custom_properties["yaw_deg"] == pytest.approx(math.degrees(0.2 + th))
    p = e.transform["position"]
    assert [p["x"], p["y"], p["z"]] == pytest.approx((m[:3, :3] @ np.array([1.0, 0.0, 0.0]) + m[:3, 3]).tolist())


def test_yaw_composition_agrees_with_the_rotation_matrices():
    th, yaw = 0.8, -0.3
    m = _m(Rotation.from_euler("y", th))
    new = reframe_candidate(_cand({"rotation": [0.0, yaw, 0.0]}), m, None).entities["e"].transform["rotation"][1]
    assert Rotation.from_euler("y", new).as_matrix() == pytest.approx(m[:3, :3] @ Rotation.from_euler("y", yaw).as_matrix())


def test_explicit_wxyz_quaternion_is_composed_exactly_under_a_general_rotation():
    r_m, r_e = Rotation.from_euler("xyz", [0.3, -0.4, 0.2]), Rotation.from_euler("y", 0.6)
    x, y, z, w = r_e.as_quat()
    got = reframe_candidate(_cand({"rotation": {"w": w, "x": x, "y": y, "z": z}}), _m(r_m), None).entities["e"].transform["rotation"]
    q = Rotation.from_quat([got["x"], got["y"], got["z"], got["w"]])
    assert q.as_matrix() == pytest.approx((r_m * r_e).as_matrix())


def test_direction_fields_rotate_and_point_fields_move():
    m = _m(Rotation.from_euler("y", math.pi / 2), (0.0, 0.0, 10.0))
    cp = reframe_candidate(_cand(cp={"normal": [1.0, 0.0, 0.0], "start_xyz_m": [1.0, 0.0, 0.0], "yaw_rad": 0.0}), m, None).entities["e"].custom_properties
    assert cp["normal"] == pytest.approx((m[:3, :3] @ np.array([1.0, 0.0, 0.0])).tolist())  # a direction: no translation
    assert cp["start_xyz_m"] == pytest.approx((m[:3, :3] @ np.array([1.0, 0.0, 0.0]) + m[:3, 3]).tolist())  # a point


def test_translation_only_leaves_any_orientation_representation_untouched():
    m = _m(Rotation.identity(), (4.0, 0.0, -2.0))
    e = reframe_candidate(_cand({"rotation": [0.0, 0.0, 0.0, 1.0], "rotation_deg": 30.0}), m, None).entities["e"]
    assert e.transform["rotation"] == [0.0, 0.0, 0.0, 1.0] and e.transform["rotation_deg"] == 30.0
    assert e.transform["position"]["x"] == pytest.approx(5.0)


@pytest.mark.parametrize("transform,cp", [
    ({"rotation": [0.0, 0.0, 0.0, 1.0]}, None),  # 4-list: [w,x,y,z] and [x,y,z,w] both exist in this repo
    ({"rotation_deg": 30.0}, None),  # unknown convention
    ({"orientation": [0, 0, 0]}, None),
    ({"rotation": [0.3, 0.2, 0.0]}, None),  # Euler with roll: cannot be composed in the yaw representation
    (None, {"footprint_polygon_m": [[0, 0], [1, 0], [1, 1]]}),  # 2D plan field with no footprint basis
])
def test_unrepresentable_orientation_fields_fail_closed(transform, cp):
    _refuses(_cand(transform, cp), _m(Rotation.from_euler("y", 0.4)))


def test_a_general_rotation_cannot_be_written_into_a_yaw_only_representation():
    general = _m(Rotation.from_euler("xyz", [0.2, 0.4, 0.1]))
    _refuses(_cand({"rotation": [0.0, 0.2, 0.0]}), general)
    _refuses(_cand(cp={"yaw_rad": 0.2}), general)


def test_non_y_up_candidates_with_orientation_fail_closed():
    _refuses(_cand({"rotation": [0.0, 0.2, 0.0]}, up=[0.0, 0.0, 1.0]), _m(Rotation.from_euler("y", 0.4)))


def test_orientation_failure_through_the_api_refuses_the_proposal_and_persists_nothing(client, tmp_path, monkeypatch):  # noqa: F811
    wid = _target(client, tmp_path, monkeypatch)
    wall = _wall("w_new", (1, 1, 1))
    wall.transform["rotation"] = [0.0, 0.2, 0.0]
    sid, *_ = second_session(client, entities=[wall])
    res = _propose(client, wid, sid)  # the measured registration is a rotation about Z, not +Y
    assert res.status_code == 409 and "cannot re-express" in res.json()["detail"], res.text
    import apps.api.worldstore_service as ws
    assert not list((ws.worldstore_root() / "adoption-proposals").glob("*.json"))
