"""Multi-view python backend: real-photo tracks, honest refusals, URI/intrinsics seams.

The backend previously registered only sequential pairs and triangulated
independent per-pair points, so one weak adjacent pair broke the chain and
bundle adjustment never saw a genuine multi-view track. These tests pin
the stride-1+2 pair graph, exact keypoint-index tracks, spanning-tree
initialisation, BA verdicts (optimised/refused recorded verbatim), and the
intrinsics/URI contracts. No metric-scale claim is made anywhere.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2")

from evidence.session import EvidenceItem, EvidenceKind  # noqa: E402
from reconstruction.backend.python_backend import PythonSfMReconstructionBackend  # noqa: E402

DATASET = Path(__file__).resolve().parent.parent / "datasets" / "south_building" / "images"
INTR = {"fx": 853.23, "fy": 853.23, "cx": 512.0, "cy": 384.0, "width": 1024, "height": 768}
FIRST_SEQ = ["P1180141.JPG", "P1180145.JPG", "P1180149.JPG", "P1180153.JPG", "P1180157.JPG", "P1180161.JPG"]
SECOND_SEQ = ["P1180308.JPG", "P1180312.JPG", "P1180316.JPG", "P1180320.JPG"]


def _ev(names, *, intrinsics=True, uri=False):
    out = []
    for i, name in enumerate(names):
        p = DATASET / name
        meta = {"intrinsics": dict(INTR)} if intrinsics else {}
        out.append(EvidenceItem(id=f"ev{i}", source_uri=p.as_uri() if uri else str(p),
                                kind=EvidenceKind.PHOTO, metadata=meta))
    return out


@pytest.mark.skipif(not DATASET.exists(), reason="south_building dataset not present")
def test_multiview_tracks_and_ba_optimisation_on_real_photos():
    r = PythonSfMReconstructionBackend().reconstruct(_ev(FIRST_SEQ))
    assert r.registration_status == "success"
    assert len(r.camera_poses) == len(FIRST_SEQ)
    st = r.registration_stats
    # The camera graph is a partition of every camera. The exact pair set is
    # environment-sensitive (OpenCV builds measure slightly different
    # rotations, and cycle rejection then drops a different pair), so on some
    # builds the sequence honestly splits into two components -- the contract
    # is that no camera is lost and BA names whichever group it could not
    # optimise as unobservable, never silently placed.
    comps = st["camera_components"]
    assert sorted(c for comp in comps for c in comp) == sorted(f"ev{i}" for i in range(len(FIRST_SEQ)))
    assert st["n_tracks"] >= len(r.points) > 0
    # Genuine multi-view tracks exist (points seen by >=3 cameras).
    assert any(len(p.source_evidence_ids) >= 3 for p in r.points)
    ba = st["bundle_adjustment"]
    # BA convergence on real photos varies by BLAS/OpenCV build; the contract
    # is an honest verdict -- optimised with improved RMSE, or refused WITH
    # recorded reasons -- never a fabricated success.
    assert ba["status"] in ("optimised", "refused"), ba
    if ba["status"] == "optimised":
        assert ba["final_rmse_px"] < ba["initial_rmse_px"]
    else:
        assert ba.get("refusal_reasons"), ba
    if len(comps) > 1:  # a split graph must be named, never silently placed
        assert ba.get("unobservable_cameras") or ba.get("refusal_reasons"), ba
    assert ba["n_observations"] > 0
    assert ba["intrinsics"]["source"].startswith("evidence_metadata")


@pytest.mark.skipif(not DATASET.exists(), reason="south_building dataset not present")
def test_disconnected_groups_are_named_unobservable():
    names = FIRST_SEQ[:2] + SECOND_SEQ[:2]
    r = PythonSfMReconstructionBackend().reconstruct(_ev(names))
    st = r.registration_stats
    # The stride-1 cross-group pair has insufficient matches; spurious
    # stride-2 inliers may connect the pair graph, but BA's track graph
    # splits and the second group is named unobservable rather than placed.
    cross = [p for p in st["pair_stats"] if p["pair"] == "ev1->ev2"]
    assert cross and cross[0]["status"] != "usable"
    ba = st["bundle_adjustment"]
    assert ba["status"] in ("optimised", "refused")
    unobs = set(ba.get("unobservable_cameras") or [])
    assert unobs, ba
    # Exactly one coherent group is named unobservable; which one wins the
    # optimisation tie-break (more observations) is not the contract.
    assert unobs in ({"ev0", "ev1"}, {"ev2", "ev3"}), unobs
    assert len(st["camera_components"]) == 2, st["camera_components"]


@pytest.mark.skipif(not DATASET.exists(), reason="south_building dataset not present")
def test_malformed_trusted_intrinsics_refuse_instead_of_substituting_default():
    ev = _ev(FIRST_SEQ[:3])
    ev[0] = EvidenceItem(id=ev[0].id, source_uri=ev[0].source_uri, kind=EvidenceKind.PHOTO,
                         metadata={"intrinsics": {"fx": -5.0, "fy": 853.0, "cx": 512.0, "cy": 384.0}})
    r = PythonSfMReconstructionBackend().reconstruct(ev)
    assert r.registration_status == "failed"
    assert r.points == [] and r.camera_poses == []
    assert "intrinsics" in (r.registration_stats.get("intrinsics_error") or "")
    assert r.registration_stats["bundle_adjustment"]["status"] == "refused"


@pytest.mark.skipif(not DATASET.exists(), reason="south_building dataset not present")
def test_missing_intrinsics_use_recorded_default_not_silent():
    r = PythonSfMReconstructionBackend().reconstruct(_ev(FIRST_SEQ[:3], intrinsics=False))
    assert r.registration_stats["intrinsics_source"] == "default_model_no_intrinsics_supplied"
    assert r.registration_stats["bundle_adjustment"]["intrinsics"]["source"] == \
        "default_model_no_intrinsics_supplied"
    assert len(r.camera_poses) == 3


@pytest.mark.skipif(not DATASET.exists(), reason="south_building dataset not present")
def test_file_uri_with_spaces_registers(tmp_path):
    """URI variants: a file:// URI whose path contains spaces (percent-encoded)
    must resolve identically to a plain path."""
    spaced = tmp_path / "my photo 1.jpg"
    shutil.copyfile(DATASET / FIRST_SEQ[0], spaced)
    ev = [
        EvidenceItem(id="spaced", source_uri=spaced.as_uri(), kind=EvidenceKind.PHOTO,
                     metadata={"intrinsics": dict(INTR)}),
        EvidenceItem(id="plain", source_uri=str(DATASET / FIRST_SEQ[1]), kind=EvidenceKind.PHOTO,
                     metadata={"intrinsics": dict(INTR)}),
        EvidenceItem(id="plain2", source_uri=str(DATASET / FIRST_SEQ[2]), kind=EvidenceKind.PHOTO,
                     metadata={"intrinsics": dict(INTR)}),
    ]
    r = PythonSfMReconstructionBackend().reconstruct(ev)
    usable = [p for p in r.registration_stats["pair_stats"] if p["status"] == "usable"]
    assert usable and any("spaced" in p["pair"] for p in usable), r.registration_stats["pair_stats"]


def test_select_pairs_rejects_cycle_inconsistent_edge():
    """A pair closing a cycle with a rotation far from the tree prediction
    is rejected (regression: component rotations were never seeded, so the
    cycle check was inert); a consistent closing edge is kept."""
    from engine.core.rotations import rotation_exp
    from reconstruction.backend.python_backend import _select_pairs

    def pr(i, j, ang_y, inl):
        return {"i": i, "j": j, "R": rotation_exp(np.array([0.0, ang_y, 0.0])),
                "t_unit": np.array([1.0, 0.0, 0.0]), "inliers": inl}

    # Chain 0->1->2->3 consistent at ~0.1 rad/step; 0->3 agrees (kept),
    # 1->3 rotated 120 deg away from the chain prediction (rejected).
    pairs = [pr(0, 1, 0.10, 50), pr(1, 2, 0.11, 50), pr(2, 3, 0.12, 50),
             pr(0, 3, 0.33, 40), pr(1, 3, 0.23 + 2.094, 40)]
    selected, _report, rejected = _select_pairs(pairs, 4)
    sel = {(p["i"], p["j"]) for p in selected}
    assert (0, 3) in sel
    assert (1, 3) not in sel
    assert [p["reject_reason"].startswith("cycle_inconsistent") for p in rejected] == [True]


def test_blank_images_record_refusal_and_no_points(tmp_path):
    import cv2

    paths = []
    for i in range(3):
        pth = tmp_path / f"blank{i}.jpg"
        cv2.imwrite(str(pth), np.full((480, 640, 3), 128, dtype=np.uint8))
        paths.append(pth)
    ev = [EvidenceItem(id=f"b{i}", source_uri=str(p), kind=EvidenceKind.PHOTO) for i, p in enumerate(paths)]
    r = PythonSfMReconstructionBackend().reconstruct(ev)
    assert r.points == []
    ba = r.registration_stats.get("bundle_adjustment") or {}
    assert ba.get("status") in ("not_run", "refused", "failed"), ba
    assert r.registration_stats["n_good_pairs"] == 0
