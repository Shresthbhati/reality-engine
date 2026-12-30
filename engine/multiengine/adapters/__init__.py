"""Concrete Multi-Engine Model Adapters.

Exports all model adapters across reconstruction, geometry, depth, perception,
segmentation, and tracking disciplines.
"""

from __future__ import annotations

import importlib
import inspect
import logging
import pkgutil

from engine.multiengine.adapters.appearance_tracking import (
    Dinov2EngineAdapter,
    TrackingEngineAdapter,
    probe_dinov2,
    probe_tracking,
)
from engine.multiengine.adapters.base import BaseModelEngineAdapter
from engine.multiengine.adapters.calibration_opencv import OpenCvCalibrationEngineAdapter
from engine.multiengine.adapters.depth_adapters import (
    DepthAnythingV2EngineAdapter,
    DepthAnythingV2MetricEngineAdapter,
    DepthAnythingV3EngineAdapter,
    MidasEngineAdapter,
    probe_depth_anything_v2,
    probe_depth_anything_v2_metric,
    probe_depth_anything_v3,
    probe_midas,
)
from engine.multiengine.adapters.geometry_dust3r import (
    Dust3rEngineAdapter,
    Mast3rEngineAdapter,
    probe_dust3r,
    probe_mast3r,
)
from engine.multiengine.adapters.geometry_vggt import (
    VggtEngineAdapter,
    VggtOmegaEngineAdapter,
    probe_vggt,
    probe_vggt_omega,
)
from engine.multiengine.adapters.matcher_lightglue_disk import LightGlueDiskEngineAdapter
from engine.multiengine.adapters.metric_3d_lifter import Metric3DLifterAdapter
from engine.multiengine.adapters.perception_detectors import (
    Florence2EngineAdapter,
    GroundingDinoEngineAdapter,
    MaskRCNNEngineAdapter,
    OWLv2EngineAdapter,
    OwlVitEngineAdapter,
    probe_florence2,
    probe_grounding_dino,
    probe_owlvit,
    probe_owlv2,
)
from engine.multiengine.adapters.perception_segmenters import (
    Mask2FormerEngineAdapter,
    OneFormerEngineAdapter,
    Sam2EngineAdapter,
    Sam3EngineAdapter,
    SamEngineAdapter,
    probe_mask2former,
    probe_oneformer,
    probe_sam,
    probe_sam2,
    probe_sam3,
)
from engine.multiengine.adapters.sfm_colmap import ColmapEngineAdapter
from engine.multiengine.adapters.sfm_mapanything import MapAnythingEngineAdapter, probe_mapanything
from engine.multiengine.adapters.volumetric_surface import Open3DTSDFEngineAdapter, probe_open3d
from engine.multiengine.contract import EngineAdapter, EngineSpec
from engine.multiengine.registry import EngineRegistry, RegistryError


def discover_dropins() -> dict[str, tuple[EngineSpec, type[EngineAdapter]]]:
    """Models added as one module here: ``ENGINE_SPEC`` is the manifest, ``ENGINE_ADAPTER`` the adapter class.

    A module that fails to import or declares only half is logged and left out, so it cannot break the others.
    Two modules (or a module and a built-in) with one engine id are rejected by ``EngineRegistry.register``.
    """
    found: dict[str, tuple[EngineSpec, type[EngineAdapter]]] = {}
    log = logging.getLogger(__name__)
    for info in sorted(pkgutil.iter_modules(__path__), key=lambda i: i.name):
        try:
            module = importlib.import_module(f"{__name__}.{info.name}")
        except Exception:  # noqa: BLE001 -- third-party model code; the error is logged with its traceback
            log.exception("adapter module %s failed to import; its model is not registered", info.name)
            continue
        spec = getattr(module, "ENGINE_SPEC", None)
        cls = getattr(module, "ENGINE_ADAPTER", None)
        if spec is None and cls is None:
            continue
        if not isinstance(spec, EngineSpec) or not (isinstance(cls, type) and issubclass(cls, EngineAdapter)):
            log.error("adapter module %s needs ENGINE_SPEC (EngineSpec) and ENGINE_ADAPTER (class); not registered", info.name)
            continue
        if inspect.isabstract(cls):
            log.error("adapter module %s declares an abstract ENGINE_ADAPTER (unimplemented load/infer/...); not registered", info.name)
            continue
        class_spec = getattr(cls, "spec", None)
        if class_spec is not None and (not isinstance(class_spec, EngineSpec) or class_spec.engine_id != spec.engine_id):
            log.error("adapter module %s: ENGINE_ADAPTER.spec does not match ENGINE_SPEC; not registered", info.name)
            continue
        if spec.engine_id in found:
            raise RegistryError(f"engine {spec.engine_id!r} is declared by more than one adapter module")
        found[spec.engine_id] = (spec, cls)
    return found


def _build_adapter(cls: type[EngineAdapter], spec: EngineSpec) -> EngineAdapter:
    """Build ``cls`` for ``spec``. The contract (``EngineAdapter``) needs no constructor argument -- a subclass may carry
    ``spec`` as a class attribute -- while ``BaseModelEngineAdapter`` subclasses take it in ``__init__``. Both shapes build."""
    try:
        params = list(inspect.signature(cls).parameters.values())
    except (TypeError, ValueError):  # a signature-less callable: fall back to the BaseModelEngineAdapter shape
        params = []
    positional = [
        p for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    var_positional = any(p.kind is inspect.Parameter.VAR_POSITIONAL for p in params)
    try:
        if positional and positional[0].name == "spec":
            adapter = cls(spec)
        elif var_positional and not positional:
            adapter = cls(spec)
        else:
            adapter = cls()
    except TypeError as exc:
        raise RegistryError(f"adapter {cls.__name__!r} for engine {spec.engine_id!r} could not be built: {exc}") from exc
    if getattr(adapter, "spec", None) is None:
        adapter.spec = spec
    elif adapter.spec.engine_id != spec.engine_id:
        raise RegistryError(
            f"adapter {cls.__name__!r} carries spec for {adapter.spec.engine_id!r}, not {spec.engine_id!r}"
        )
    return adapter


def create_adapters_for_registry(reg: EngineRegistry) -> dict[str, EngineAdapter]:
    """Instantiate concrete EngineAdapter objects for every registered engine specification."""
    adapters: dict[str, EngineAdapter] = {}

    mapping = {
        "colmap": ColmapEngineAdapter,
        "mapanything": MapAnythingEngineAdapter,
        "vggt": VggtEngineAdapter,
        "vggt_omega": VggtOmegaEngineAdapter,
        "dust3r": Dust3rEngineAdapter,
        "mast3r": Mast3rEngineAdapter,
        "depth_anything_v3": DepthAnythingV3EngineAdapter,
        "depth_anything": DepthAnythingV2EngineAdapter,
        "depth_anything_v2": DepthAnythingV2EngineAdapter,
        "midas": MidasEngineAdapter,
        "grounding_dino": GroundingDinoEngineAdapter,
        "florence2": Florence2EngineAdapter,
        "owlvit": OwlVitEngineAdapter,
        "owlv2": OWLv2EngineAdapter,
        "mask_rcnn": MaskRCNNEngineAdapter,
        "sam": SamEngineAdapter,
        "sam2": Sam2EngineAdapter,
        "sam3": Sam3EngineAdapter,
        "mask2former": Mask2FormerEngineAdapter,
        "oneformer": OneFormerEngineAdapter,
        "dinov2": Dinov2EngineAdapter,
        "tracking": TrackingEngineAdapter,
        "open3d_tsdf": Open3DTSDFEngineAdapter,
        "metric_3d_lifter": Metric3DLifterAdapter,
        "opencv_calibration": OpenCvCalibrationEngineAdapter,
        "lightglue_disk": LightGlueDiskEngineAdapter,
    }

    mapping.update({engine_id: cls for engine_id, (_, cls) in discover_dropins().items()})

    for spec in reg.all():
        cls = mapping.get(spec.engine_id)
        if cls is not None:
            adapters[spec.engine_id] = _build_adapter(cls, spec)

    return adapters


__all__ = [
    "BaseModelEngineAdapter",
    "ColmapEngineAdapter",
    "MapAnythingEngineAdapter",
    "VggtEngineAdapter",
    "VggtOmegaEngineAdapter",
    "Dust3rEngineAdapter",
    "Mast3rEngineAdapter",
    "DepthAnythingV3EngineAdapter",
    "DepthAnythingV2EngineAdapter",
    "DepthAnythingV2MetricEngineAdapter",
    "MidasEngineAdapter",
    "GroundingDinoEngineAdapter",
    "Florence2EngineAdapter",
    "MaskRCNNEngineAdapter",
    "OwlVitEngineAdapter",
    "OWLv2EngineAdapter",
    "SamEngineAdapter",
    "Sam2EngineAdapter",
    "Sam3EngineAdapter",
    "Mask2FormerEngineAdapter",
    "OneFormerEngineAdapter",
    "Dinov2EngineAdapter",
    "TrackingEngineAdapter",
    "Open3DTSDFEngineAdapter",
    "Metric3DLifterAdapter",
    "create_adapters_for_registry",
    "discover_dropins",
    "probe_mapanything",
    "probe_vggt",
    "probe_vggt_omega",
    "probe_dust3r",
    "probe_mast3r",
    "probe_depth_anything_v3",
    "probe_depth_anything_v2",
    "probe_depth_anything_v2_metric",
    "probe_midas",
    "probe_grounding_dino",
    "probe_florence2",
    "probe_owlvit",
    "probe_owlv2",
    "probe_sam",
    "probe_sam2",
    "probe_sam3",
    "probe_mask2former",
    "probe_oneformer",
    "probe_dinov2",
    "probe_tracking",
    "probe_open3d",
]
