"""The persisted 'why multi-view failed' text must keep the failing step's exit code."""
from types import SimpleNamespace

from engine.pipeline.stages.ladder import _why_not_used


def test_clipped_reason_keeps_exit_code_and_cause():
    detail = ("VerticalSliceError: reconstruction stage failed: all candidate backends failed or declined: "
              "ColmapReconstructionBackend: ReconstructionStepError: colmap feature_extractor failed (exit 3221226505)\n"
              "command: " + "x" * 900 + "\nstderr tail:\nTHE CAUSE")
    ladder = SimpleNamespace(prog=SimpleNamespace(attempts=[{"level": 2, "outcome": "failed", "detail": detail}]))
    text = _why_not_used(ladder)
    assert "(exit 3221226505)" in text and "THE CAUSE" in text
