"""A fused, duplicated or same-family observation is never independent evidence."""

import numpy as np
import pytest

from engine.multiengine.evidence_fusion import (
    FusionError,
    fuse_observations,
    normalize_and_fuse,
    write_fused_back,
)
from engine.multiengine.evidence_matrix import EvidenceContext, EvidenceMatrix
from engine.multiengine.fusion import fuse_point_clouds
from engine.multiengine.observation import ObservationDraft, make_observation


def _obs(engine, value=2.0, sigma=0.1, conf=0.8, task="depth", quantity="depth_value",
         predicted=None, version="v1", frame="cam:a"):
    return make_observation(
        ObservationDraft(
            task=task, quantity=quantity, source_id="img", coordinate_system=frame,
            predicted=predicted or {"value": value, "units": "meter"}, confidence=conf,
            uncertainty=None if sigma is None else {"sigma_m": sigma},
        ),
        engine_id=engine, model_version=version, execution_config={},
    )


def _depth(*obs):
    return fuse_observations(list(obs), task="depth", quantity="depth_value")


def _add(matrix, *obs):
    for o in obs:
        matrix.add(o, EvidenceContext(observation_id=o.observation_id, run_id="r"))


@pytest.mark.parametrize("second", [
    _obs("midas", version="rerun"),               # same engine, re-processed
    _obs("lift:midas"),                           # derived by lifting the same engine
])
def test_same_source_does_not_shrink_uncertainty(second):
    assert _depth(_obs("midas"), second).fused_uncertainty == pytest.approx(0.1)


def test_same_family_is_one_source_and_independent_families_shrink():
    assert _depth(_obs("dust3r"), _obs("dust3r", version="2")).fused_uncertainty == pytest.approx(0.1)
    assert _depth(_obs("midas"), _obs("dust3r")).fused_uncertainty == pytest.approx(0.1 / 2 ** 0.5)


def test_duplicates_do_not_pull_the_value_or_hide_a_conflict():
    a, b = _obs("midas", 2.0, 0.01), _obs("dust3r", 3.0, 0.01)
    dup = _obs("midas", 2.0, 0.01, version="2")
    fused = _depth(a, dup, b)
    assert fused.value == pytest.approx(2.5)
    assert fused.conflicts
    assert len(fused.contributing) == 3


def test_same_observation_passed_twice_counts_once():
    a = _obs("midas")
    assert [o.observation_id for o in _depth(a, a).contributing] == [a.observation_id]


def test_unmeasured_confidence_and_uncertainty_stay_none():
    for obs in ([_obs("midas", conf=None, sigma=None)],
                [_obs("midas", conf=None, sigma=None), _obs("dust3r", conf=None, sigma=None)]):
        fused = _depth(*obs)
        assert fused.confidence is None
        assert fused.fused_uncertainty is None
    pos = [_obs(e, task="metric3d", quantity="position", sigma=None, conf=None,
                predicted={"position": (1, 2, 3)}) for e in ("midas", "dust3r")]
    fused = fuse_observations(pos, task="metric3d", quantity="position")
    assert fused.confidence is None and fused.fused_uncertainty is None


def test_confidence_is_never_fused_as_a_value():
    with pytest.raises(FusionError):
        _depth(_obs("midas", predicted={"score": 0.9}))


def test_duplicate_boxes_neither_outvote_nor_drag():
    def box(engine, label, x, version="v1"):
        return _obs(engine, task="detection", quantity="bbox", version=version,
                    predicted={"bbox_px": (x, 0, x + 10, 10), "label": label})

    fuse = lambda obs: fuse_observations(obs, task="detection", quantity="bbox")
    same = fuse([box("midas", "chair", 0), box("midas", "chair", 0, "2"), box("dust3r", "chair", 10)])
    assert same.value[0] == pytest.approx(5.0)
    vote = fuse([box("midas", "bed", 0), box("midas", "bed", 0, "2"), box("midas", "bed", 0, "3"),
                 box("dust3r", "sofa", 0), box("vggt", "sofa", 0)])
    assert {o.predicted["label"] for o in vote.contributing} == {"sofa"}


def test_fused_row_is_refused_and_lineage_survives_reload(tmp_path):
    matrix = EvidenceMatrix(tmp_path)
    a, b = _obs("midas"), _obs("dust3r")
    other = _obs("midas", task="metric3d", quantity="depth_value", version="other-task")
    _add(matrix, a, b, other)
    [first] = normalize_and_fuse(matrix, task="depth", quantity="depth_value")
    assert [o.observation_id for o in first.contributing] == [a.observation_id, b.observation_id]
    written = write_fused_back(matrix, first, run_id="r")

    reloaded = EvidenceMatrix(tmp_path)
    row = reloaded.store.get(written.observation_id)
    ids = sorted([a.observation_id, b.observation_id])
    assert sorted(row.execution_config["fused_from"]) == ids
    assert sorted(reloaded.store.lineage(row.observation_id)) == ids
    assert reloaded.store.get(a.observation_id).to_dict() == a.to_dict()

    again = _depth(row, a, b)
    assert again.fused_uncertainty == pytest.approx(first.fused_uncertainty)
    assert row not in again.contributing
    with pytest.raises(FusionError):
        _depth(row)
    # reordered contributors are the same fusion, not a new row
    assert write_fused_back(reloaded, _depth(b, a), run_id="r").observation_id == row.observation_id


_POSE = {"position": (0, 0, 0), "rotation": (1, 0, 0, 0)}


def test_repeated_view_and_refused_cloud_add_no_point_support():
    cloud = {"points": np.array([[0.0, 0, 1], [0.0001, 0, 1]])}
    one = fuse_point_clouds([cloud], [_POSE])
    assert one.confidence == pytest.approx(1 / 3)
    for again in (fuse_point_clouds([cloud, cloud], [_POSE, _POSE]),
                  fuse_point_clouds([cloud, one], [_POSE, _POSE])):
        assert again.confidence == pytest.approx(one.confidence)
        assert again.uncertainties == pytest.approx(one.uncertainties)
    other = {"points": np.array([[0.0002, 0, 1]])}
    assert fuse_point_clouds([cloud, other], [_POSE, _POSE]).confidence == pytest.approx(2 / 3)


def test_fused_row_keeps_the_contributors_task(tmp_path):
    matrix = EvidenceMatrix(tmp_path)
    obs = [_obs(e, task="metric3d", quantity="position", predicted={"position": (1, 2, 3)})
           for e in ("midas", "dust3r")]
    _add(matrix, *obs)
    fused = fuse_observations(obs, task="metric3d", quantity="position")
    assert write_fused_back(matrix, fused, run_id="r").task == "metric3d"
