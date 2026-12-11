"""The deliverable verifier must fail on a mismatch, not only pass on a good bundle."""

from __future__ import annotations

import importlib.util
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("verify_deliverable", REPO / "scripts" / "verify_deliverable.py")
vd = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(vd)


def test_missing_artifacts_are_not_verified(tmp_path: Path) -> None:
    assert vd.verify_mesh(tmp_path / "none.ply", {})["status"] == "missing"
    assert vd.verify_cloud(tmp_path / "none.ply", {})["status"] == "missing"
    assert vd.verify_sparse(tmp_path / "none", {})["status"] == "missing"


def test_depth_record_mismatch_is_caught() -> None:
    record = {
        "registered_images": 3,
        "aligned_views": 2,  # claims 2 but only one row says aligned
        "views": [
            {"source": "a", "status": "aligned"},
            {"source": "b", "status": "unaligned"},
            {"source": "c", "status": "unaligned"},
        ],
        "consistency": {"status": "consistent", "contradiction_count": 4, "units": ["sfm_units"]},
        "consistency_pixel_space": {"status": "contradictions", "contradiction_count": 0, "units": ["sfm_units"]},
    }
    out = vd.verify_depth_record(record)
    assert out["status"] == "mismatch"
    text = " ".join(out["problems"])
    assert "aligned_views" in text
    assert "consistent with 4 contradictions" in text or "status consistent" in text


def test_consistent_depth_record_passes() -> None:
    record = {
        "registered_images": 2,
        "aligned_views": 1,
        "views": [{"source": "a", "status": "aligned"}, {"source": "b", "status": "unaligned"}],
        "consistency": {"status": "insufficient_evidence", "contradiction_count": 0, "units": ["sfm_units"]},
        "consistency_pixel_space": {"status": "consistent", "contradiction_count": 0, "units": ["sfm_units"]},
    }
    assert vd.verify_depth_record(record)["status"] == "verified"
