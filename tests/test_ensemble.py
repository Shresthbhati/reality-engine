"""Ensemble rules: hypotheses are immutable, families are one vote, alignment handles both depth conventions."""

import numpy as np
import pytest

from engine.multiengine import ensemble as ens


def test_a_hypothesis_is_never_overwritten_and_tampering_is_caught(tmp_path):
    store = ens.HypothesisStore(tmp_path)
    first = store.put("zoedepth", "r1", "abc", np.ones((2, 2)), seconds=1)
    again = store.put("zoedepth", "r1", "abc", np.zeros((2, 2)), seconds=9)
    assert again == first and store.depth(first).sum() == 4
    (tmp_path / f"{first['id']}.npy").write_bytes(b"changed")
    with pytest.raises(ValueError, match="recorded hash"):
        store.depth(first)


@pytest.mark.parametrize("convention", [lambda z: 3 * z + 2, lambda z: 5 / z + 0.1])
def test_alignment_recovers_depth_and_inverse_depth_predictions(convention):
    z = np.linspace(2, 30, 200)
    pred = convention(z)
    a, b, inverse = ens.align(pred, z)
    assert ens.abs_rel(ens._apply(pred, a, b, inverse), z) < 1e-3


def test_copies_of_one_family_cannot_outvote_two_others():
    right, wrong = np.full((3,), 10.0), np.full((3,), 20.0)
    fused, disagreement = ens.fuse({"depth_anything_a": wrong, "depth_anything_b": wrong, "depth_anything_c": wrong,
                                    "zoedepth": right, "depth_pro": right})
    assert np.allclose(fused, 10.0) and np.allclose(disagreement, 0.0)


def test_evaluate_scores_on_points_it_did_not_fit():
    rng = np.random.default_rng(1)
    z = rng.uniform(2, 20, 400)
    depth = z.reshape(20, 20)
    uv = np.stack([np.tile(np.arange(20), 20), np.repeat(np.arange(20), 20)], 1).astype(float)
    result = ens.evaluate({"zoedepth": depth, "depth_pro": depth * rng.lognormal(0, 0.3, depth.shape)}, uv, z)
    assert result["best_model_by_fit"] == "zoedepth"
    assert result["models"]["zoedepth"] < 0.01 < result["models"]["depth_pro"]
    assert result["disagreement_map"].shape == (20, 20)
