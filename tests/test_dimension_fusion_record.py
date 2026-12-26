"""B14 wiring: an entity's dimensions come from fuse() over its per-view extents, with used / rejected observation ids."""
from types import SimpleNamespace as N

import pytest

from engine.pipeline.dimension_record import fuse_entity_dimensions


def _h(i, w, sigma=0.05, ext=True):
    return N(evidence_id=f"img{i}", region_id="r0", sigma_m=sigma, metric_extents_m=(w, 1.0, 0.5) if ext else None)


def _run(hyps):
    ent = N(custom_properties={"width_m": 9.9}, observations=[])
    fact = fuse_entity_dimensions(ent, N(source_hypotheses=hyps))
    return ent.custom_properties, fact


def test_outlier_view_is_rejected_and_listed():
    props, fact = _run([_h(0, 4.00), _h(1, 4.01), _h(2, 3.99), _h(3, 9.0)])
    assert fact is True and props["width_m"] == pytest.approx(4.0, abs=0.01)
    rec = props["dimension_fusion"]["width_m"]
    assert rec["rejected"] == ["img3|r0"] and "img0|r0" in rec["used"]
    assert props["volume_m3"] == pytest.approx(props["width_m"] * 0.5)


@pytest.mark.parametrize("hyps", [[_h(0, 4.0)], [_h(0, 4.0), _h(1, 4.1, sigma=None)], [_h(0, 4.0), _h(1, 4.1, ext=False)]])
def test_unknown_sigma_or_scale_or_single_view_leaves_values_alone(hyps):
    props, fact = _run(hyps)
    assert fact is False and props == {"width_m": 9.9}
