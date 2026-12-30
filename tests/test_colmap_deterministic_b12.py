import sys
import uuid
from pathlib import Path

import pytest

from reconstruction.backend.colmap_backend import ColmapReconstructionBackend
from reconstruction.backend.colmap_config import ColmapConfig
from evidence.session import EvidenceItem, EvidenceKind

pytestmark = [pytest.mark.requires("dataset:south_building")]


def test_colmap_deterministic_policy_defaults():
    # By default, <= 60 images is deterministic
    b = ColmapReconstructionBackend()
    assert b.is_deterministic(10) is True
    assert b.is_deterministic(60) is True
    assert b.is_deterministic(61) is False
    assert b.is_deterministic(120) is False


def test_colmap_deterministic_override():
    # Explicit True forces deterministic even for 200 images
    b_true = ColmapReconstructionBackend(deterministic=True)
    assert b_true.is_deterministic(200) is True

    # Explicit False disables deterministic even for 5 images
    b_false = ColmapReconstructionBackend(deterministic=False)
    assert b_false.is_deterministic(5) is False


def test_colmap_config_deterministic_field():
    cfg = ColmapConfig(deterministic=True)
    b = ColmapReconstructionBackend(config=cfg)
    assert b.is_deterministic(100) is True


def test_colmap_version_query():
    b = ColmapReconstructionBackend()
    ver = b._get_colmap_version()
    assert "COLMAP" in ver


class _Stop(Exception):
    pass


def _order_seen_by_colmap(tmp_path, ids):
    """Photo contents in the order COLMAP reads the image folder (sorted filenames), for the given evidence ids."""
    items = []
    for n, eid in enumerate(ids):
        src = tmp_path / f"{eid}.jpg"
        src.write_bytes(b"photo-%d" % n)
        items.append(EvidenceItem(id=eid, kind=EvidenceKind.PHOTO, source_uri=src.as_uri()))
    seen = []

    def fake_step(step, args, env):
        folder = Path(args[args.index("--image_path") + 1])
        seen.extend(p.read_bytes() for p in sorted(folder.rglob("*.jpg")))
        raise _Stop

    backend = ColmapReconstructionBackend(colmap_binary=sys.executable, use_gpu=False, robust_sift=False)
    backend._run_step = fake_step
    with pytest.raises(_Stop):
        backend.reconstruct(items)
    return seen


def test_image_order_does_not_depend_on_evidence_ids(tmp_path):
    """Ids are random per upload: the same photos must still reach COLMAP in the same order."""
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
    assert (_order_seen_by_colmap(tmp_path / "a", ["aaa", "bbb", "ccc"])
            == _order_seen_by_colmap(tmp_path / "b", ["zzz", "mmm", "ddd"]))


@pytest.mark.slow
def test_two_real_runs_register_the_same_images(tmp_path):
    """BUILD_SPEC B12 acceptance: same 10 photos twice (fresh ids) -> same registered set, points within 1 %."""
    photos = sorted((Path(__file__).parents[1] / "datasets" / "south_building" / "images").glob("*.JPG"))[:10]
    if len(photos) < 10 or not ColmapReconstructionBackend()._colmap_available()[0]:
        pytest.skip("needs the COLMAP binary and datasets/south_building")
    runs = []
    for _ in range(2):
        items = [EvidenceItem(id=uuid.uuid4().hex, kind=EvidenceKind.PHOTO, source_uri=p.as_uri()) for p in photos]
        backend = ColmapReconstructionBackend()
        result = backend.reconstruct(items)
        name_by_id = {it.id: p.name for it, p in zip(items, photos)}
        runs.append((sorted(name_by_id[c.evidence_id] for c in result.camera_poses), len(result.points)))
        assert backend.last_run_info["seed"] == 0 and "COLMAP" in backend.last_run_info["colmap_version"]
    print("runs:", [(len(r), n) for r, n in runs])
    assert runs[0][0] == runs[1][0]
    assert abs(runs[0][1] - runs[1][1]) <= 0.01 * max(runs[0][1], runs[1][1])


def test_consumers_read_the_evidence_id_back_from_a_content_name(tmp_path):
    """COLMAP's file name is content-first; every reader of a model or database must still get the id (or old file name)."""
    from reconstruction.capture_readiness import load_colmap_text_model
    from reconstruction.image_names import content_name, evidence_id_of, plain_name
    from reconstruction.registration_diagnostics import ColmapModel

    src = tmp_path / "up.load.JPG"
    src.write_bytes(b"photo")
    name = f"size_4x3/{content_name('ev.1', src)}"
    assert evidence_id_of(name) == "ev.1" and plain_name(name) == "size_4x3/ev.1.JPG"
    assert evidence_id_of("P1180141.JPG") == "P1180141"
    (tmp_path / "cameras.txt").write_text("1 PINHOLE 4 3 2 2 2 1\n")
    (tmp_path / "images.txt").write_text(f"1 1 0 0 0 0 0 0 1 {name}\n1 1 -1\n")
    (tmp_path / "points3D.txt").write_text("")
    assert list(load_colmap_text_model(tmp_path)["cameras"]) == ["ev.1"]
    assert ColmapModel.read(tmp_path).images[0]["name"] == "size_4x3/ev.1.JPG"
