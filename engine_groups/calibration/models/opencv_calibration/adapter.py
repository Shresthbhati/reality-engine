"""OpenCV camera calibration model adapter.

Thin adapter around real OpenCV calibration
(cv2.calibrateCamera / calibrateCameraExtended on object-image point
correspondences). Produces intrinsics, distortion coefficients,
extrinsics and reprojection error as measured evidence -- never faked.
"""

from __future__ import annotations

from typing import Any, Optional

import cv2
import numpy as np

from engine_contracts.base_model_adapter import BaseModelAdapter
from engine_contracts.core_contracts import ResourceDeclaration
from engine_contracts.evidence_contract import Evidence, EvidenceBundle
from engine_contracts.model_io import ModelInput, ModelOutput
from engine_contracts.provenance_contract import EvidenceState, Provenance


class OpenCvCalibrationAdapter(BaseModelAdapter):
    """Model adapter for OpenCV camera calibration."""

    adapter_id = "opencv_calibration_adapter"
    adapter_version = "1.0.0"
    model_id = "opencv_calibration"
    port_id = "calibration_port_001"

    def __init__(self) -> None:
        self._loaded = True  # OpenCV is a library, not a loadable checkpoint

    def model_id(self) -> str:
        return self.model_id

    def port_id(self) -> str:
        return self.port_id

    def declare_capabilities(self) -> dict:
        return {
            "task": "intrinsic_calibration",
            "output_types": ["camera_intrinsics", "distortion_model", "camera_extrinsics"],
            "input_formats": ["image_pair", "point_correspondence"],
            "supported_backends": ["cpu"],
            "is_metric": False,
            "notes": "Reprojection error is measured, not claimed.",
        }

    def declare_resources(self) -> ResourceDeclaration:
        return ResourceDeclaration(
            vram_mb=None,
            ram_mb=None,
            cpu_cores=None,
            gpu_required=False,
            preferred_backends=["cpu"],
        )

    def load(self) -> None:
        self._loaded = True

    def unload(self) -> None:
        self._loaded = False

    def is_loaded(self) -> bool:
        return self._loaded

    def health(self) -> dict:
        return {
            "adapter_id": self.adapter_id,
            "model_id": self.model_id,
            "loaded": self._loaded,
            "opencv_version": cv2.__version__,
            "licence": "Apache-2.0",
        }

    def run(self, model_input: ModelInput) -> ModelOutput:
        payload = model_input.payload or {}
        object_points = payload.get("object_points")  # list of 3D points per view
        image_points = payload.get("image_points")  # list of 2D points per view
        image_size = payload.get("image_size")  # (width, height)
        camera_matrix = payload.get("camera_matrix")  # optional initial guess
        dist_coeffs = payload.get("dist_coeffs")  # optional initial guess
        flags = int(payload.get("flags", cv2.CALIB_FIX_K3 + cv2.CALIB_FIX_K4 + cv2.CALIB_FIX_K5))

        if object_points is None or image_points is None or image_size is None:
            return ModelOutput(
                model_id=self.model_id,
                adapter_id=self.adapter_id,
                adapter_version=self.adapter_version,
                results=EvidenceBundle(),
                provenance=Provenance(source="opencv_calibration_adapter"),
                errors=["object_points, image_points and image_size are required"],
            )

        obj_pts = [np.asarray(p, dtype=np.float64) for p in object_points]
        img_pts = [np.asarray(p, dtype=np.float64) for p in image_points]
        w, h = int(image_size[0]), int(image_size[1])

        mtx = np.asarray(camera_matrix, dtype=np.float64) if camera_matrix is not None else None
        dist = np.asarray(dist_coeffs, dtype=np.float64) if dist_coeffs is not None else None

        rms, mtx_out, dist_out, rvecs, tvecs = cv2.calibrateCameraExtended(
            obj_pts, img_pts, (w, h), mtx, dist, flags=flags
        )

        bundle = EvidenceBundle()
        provenance = Provenance(
            source="opencv_calibration",
            configuration={
                "flags": flags,
                "num_views": len(obj_pts),
                "image_size": [w, h],
            },
        )
        bundle.add(
            Evidence(
                state=EvidenceState.PREDICTED,
                payload={
                    "reprojection_error_rms": float(rms),
                    "camera_matrix": mtx_out.tolist(),
                    "distortion_coefficients": dist_out.tolist(),
                    "image_size": [w, h],
                    "num_views": len(obj_pts),
                },
                provenance=provenance,
                metadata={"rvecs": [r.tolist() for r in rvecs], "tvecs": [t.tolist() for t in tvecs]},
            )
        )
        return ModelOutput(
            model_id=self.model_id,
            adapter_id=self.adapter_id,
            adapter_version=self.adapter_version,
            results=bundle,
            provenance=Provenance(source="opencv_calibration_adapter"),
            runtime_seconds=None,
        )

    def validate_output(self, model_output: ModelOutput) -> bool:
        if not model_output.ok():
            return False
        return any(item.payload is not None for item in model_output.results.items)
