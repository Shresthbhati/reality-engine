"""Photos that do not overlap are the photos' problem; a missing engine is not."""

from engine.pipeline.guidance import _engine_unavailable

SUMMARY = "reconstruction stage failed: all candidate backends failed or declined: "


def test_a_mapper_that_ran_and_found_no_pair_is_not_an_unavailable_engine():
    assert not _engine_unavailable(SUMMARY + "ColmapReconstructionBackend: colmap mapper failed: no initial pair")


def test_a_missing_binary_still_is():
    assert _engine_unavailable(SUMMARY + "ColmapReconstructionBackend: colmap was not found")
