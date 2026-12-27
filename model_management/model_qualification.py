"""Model qualification: full qualification workflow."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional

from .checkpoint_verifier import CheckpointResult, CheckpointVerifier
from .model_smoke_test import ModelSmokeTest, SmokeResult


@dataclass
class QualificationResult:
    model_id: str
    qualified: bool
    checkpoint: CheckpointResult
    smoke: SmokeResult
    error: Optional[str] = None


class ModelQualifier:
    def __init__(self, checkpoint_root: str) -> None:
        self.checkpoint_root = checkpoint_root
        self.verifier = CheckpointVerifier()
        self.smoke = ModelSmokeTest()

    def qualify(self, model_id: str, checkpoint_path: str,
                expected_hash: Optional[str] = None,
                infer: Optional[Callable[[], Any]] = None) -> QualificationResult:
        checkpoint = self.verifier.verify(checkpoint_path, expected_sha256=expected_hash)
        smoke = SmokeResult(model_id=model_id, passed=True)
        if not checkpoint.ok:
            return QualificationResult(model_id=model_id, qualified=False,
                                       checkpoint=checkpoint, smoke=smoke,
                                       error="checkpoint verification failed")
        if infer is not None:
            smoke = self.smoke.run(model_id, infer)
            if not smoke.passed:
                return QualificationResult(model_id=model_id, qualified=False,
                                           checkpoint=checkpoint, smoke=smoke,
                                           error="smoke test failed")
        return QualificationResult(model_id=model_id, qualified=True,
                                   checkpoint=checkpoint, smoke=smoke)
