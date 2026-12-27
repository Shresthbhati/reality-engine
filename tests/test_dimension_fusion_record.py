"""B14 wiring: an entity's dimensions come from fuse() over its per-view extents, with used / rejected observation ids."""
from types import SimpleNamespace as N

import numpy as np
import pytest

from engine.pipeline.dimension_record import fuse_entity_dimensions
from reconstruction.frame import canonicalize_frame
from tests.test_frame_inheritance import _result
from world_ir import Vector3


def _h(i, w, sigma=0.05, ext=True):
    return N(evidence_id=f"img{i}", region_id="r0", sigma_m=sigma, metric_extents_m=(w, 1.0, 0.5) if ext else None)


def _box():
    return N(bounds_min=Vector3(0.0, 0.0, 0.0), bounds_max=Vector3(8.0, 2.0, 2.0))


def _run(hyps, box=None):
    ent = N(custom_properties={"width_m": 9.9}, observations=[])
    fact = fuse_entity_dimensions(ent, N(source_hypotheses=hyps), box or _box())
    return ent.custom_properties, fact


def test_outlier_view_is_rejected_and_listed():
    props, fact = _run([_h(0, 4.00), _h(1, 4.01), _h(2, 3.99), _h(3, 9.0)])
    assert fact is True and props["width_m"] == pytest.approx(4.0, abs=0.01)
    rec = props["dimension_fusion"]["width_m"]
    assert rec["rejected"] == ["img3|r0"] and "img0|r0" in rec["used"]
    assert props["volume_m3"] == pytest.approx(props["width_m"] * 0.5)


@pytest.mark.parametrize("hyps", [[_h(0, 4.0)], [_h(0, 4.0), _h(1, 4.1, sigma=None)], [_h(0, 4.0), _h(1, 4.1, ext=False)]])
def test_unknown_sigma_or_scale_or_single_view_leaves_values_alone(hyps):
    box = _box()
    props, fact = _run(hyps, box)
    assert fact is False and props == {"width_m": 9.9} and box == _box()


def test_box_bounds_take_the_fused_size_about_the_same_centre():
    box = _box()   # centre (4, 1, 1)
    props, _ = _run([_h(0, 4.02, 0.02), _h(1, 4.18, 0.10), _h(2, 3.72, 0.30)], box)
    for axis, key in zip("xyz", ("width_m", "height_m", "depth_m")):
        lo, hi = getattr(box.bounds_min, axis), getattr(box.bounds_max, axis)
        assert hi - lo == pytest.approx(props[key])
        assert (hi + lo) / 2 == pytest.approx({"x": 4.0, "y": 1.0, "z": 1.0}[axis])


def test_pipeline_up_axis_is_y_so_height_is_the_y_extent():
    """A capture whose raw frame is Z-up comes out of frame canonicalization with the floor normal along +Y."""
    res, _ = canonicalize_frame(_result(81, 20, transform=lambda p: (p[0], -p[2], p[1])), seed=1)
    floor = np.array([p.position for p in res.points[:81]])
    assert np.ptp(floor[:, 1]) < 0.1 and np.ptp(floor[:, 0]) > 1 and np.ptp(floor[:, 2]) > 1
    assert min(c.position[1] for c in res.camera_poses) > floor[:, 1].max()
