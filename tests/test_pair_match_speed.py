"""The faster pair matching (restricted reverse pass, pairs in threads) must give the same verdicts as the plain way."""
import numpy as np
import pytest

from reconstruction.matching.sift import SiftMatcher
from reconstruction.scene_identity import group_images, make_pair_verifier

cv2 = pytest.importorskip("cv2")


@pytest.fixture(scope="module")
def paths(tmp_path_factory):
    d = tmp_path_factory.mktemp("views")
    rng = np.random.default_rng(1)
    scenes = [cv2.GaussianBlur(rng.integers(0, 256, (600, 900), np.uint8), (0, 0), 2) for _ in range(2)]
    out = {}
    for i in range(6):  # two places, three overlapping crops each
        p = d / f"{i}.png"
        cv2.imwrite(str(p), scenes[i % 2][:, (i // 2) * 120:(i // 2) * 120 + 600])
        out[str(i)] = p
    return out


def test_matcher_equals_full_mutual_nearest_neighbour(paths):
    m = SiftMatcher(paths)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    for a, b in [("0", "2"), ("0", "1"), ("3", "5")]:
        da, db = m._features(a)[1], m._features(b)[1]
        back = {x.queryIdx: x.trainIdx for x in bf.match(db, da)}
        good = [x for x, y in bf.knnMatch(da, db, k=2)
                if x.distance < m.ratio * y.distance and back.get(x.trainIdx) == x.queryIdx]
        assert m.match(a, b).matches == len(good)


def test_threaded_grouping_equals_serial(paths):
    ids = list(paths)
    threaded = make_pair_verifier(paths, matcher_name="sift")
    assert threaded.many is not None
    serial = make_pair_verifier(paths, matcher_name="sift")
    want = group_images(ids, lambda a, b: serial(a, b))  # a bare callable takes the serial path
    assert group_images(ids, threaded).to_dict() == want.to_dict()
    assert want.verified_pairs  # the fixture does link something
