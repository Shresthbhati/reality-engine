"""OpenCV intrinsic calibration as an engine (wraps the ``engine_groups`` model adapter).

Request payload: ``object_points`` and ``image_points`` (one list per view) and ``image_size`` [width, height].
"""

from __future__ import annotations

import importlib.util
from collections.abc import Sequence

from engine.multiengine.adapters.base import BaseModelEngineAdapter
from engine.multiengine.contract import (
    Availability,
    AvailabilityStatus,
    Device,
    EngineError,
    EngineErrorKind,
    EngineRequest,
    EngineSpec,
    Task,
)
from engine.multiengine.observation import ObservationDraft

_REQUIRED = ("object_points", "image_points", "image_size")


def _probe() -> Availability:
    if importlib.util.find_spec("cv2") is None:
        return Availability(AvailabilityStatus.BLOCKED, "opencv-python is required", "install opencv-python")
    return Availability(AvailabilityStatus.AVAILABLE, "OpenCV importable; no checkpoint needed", evidence=("cv2 importable",))


class OpenCvCalibrationEngineAdapter(BaseModelEngineAdapter):
    def validate_input(self, request: EngineRequest) -> None:
        super().validate_input(request)
        missing = [k for k in _REQUIRED if request.payload.get(k) is None]
        if missing:
            raise EngineError(EngineErrorKind.INVALID_INPUT, f"calibration needs payload {', '.join(missing)}")

    def _load_model_weights(self, device: Device) -> None:
        from engine_groups.calibration.models.opencv_calibration.adapter import (
            OpenCvCalibrationAdapter,
        )

        self._model = OpenCvCalibrationAdapter()

    def infer(self, request: EngineRequest) -> Sequence[ObservationDraft]:
        from engine_contracts.model_io import ModelInput

        out = self._model.run(ModelInput(model_id=self._model.model_id(), payload=dict(request.payload),
                                        format="point_correspondence"))
        if not out.ok():
            raise EngineError(EngineErrorKind.MODEL_ERROR, "; ".join(out.errors))
        return [ObservationDraft(
            task=Task.CALIBRATION.value,
            quantity="camera_intrinsics",
            source_id=request.sources[0],
            coordinate_system="camera",
            predicted=dict(out.results.items[0].payload),
        )]


SPEC = EngineSpec(
    engine_id="opencv_calibration",
    name="OpenCV intrinsic calibration",
    version="1.0.0",
    tasks=frozenset({Task.CALIBRATION}),
    input_schema="object_image_point_correspondences",
    output_schema="camera_intrinsics",
    probe=_probe,
    family="opencv",
    dependencies=("cv2",),
    licence="Apache-2.0",
    commercial_ok=True,
    limitations=("needs point correspondences; it does not detect a calibration target",),
    tests=("tests/test_engine_groups_registry.py",),
    integration="adapter",
)
