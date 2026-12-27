"""Geometry, measurement, resource, parameter, execution and error contracts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .provenance_contract import Provenance


@dataclass
class GeometryReference:
    kind: str  # "point_cloud", "mesh", "gaussian_splat", "nerf", "sdf", "voxel", "brep", "nurbs", "cad"
    location: str
    representation: Optional[str] = None
    coordinate_frame: Optional[str] = None
    provenance: Optional[Provenance] = None


@dataclass
class Measurement:
    quantity: str
    value: float
    unit: str
    uncertainty: Optional[float] = None
    reference: Optional[str] = None
    provenance: Optional[Provenance] = None


@dataclass
class ResourceDeclaration:
    vram_mb: Optional[int] = None
    ram_mb: Optional[int] = None
    cpu_cores: Optional[float] = None
    gpu_required: bool = False
    preferred_backends: List[str] = field(default_factory=list)


@dataclass
class ParameterDefinition:
    name: str
    type: str  # "float", "int", "bool", "str", "enum"
    default: Any = None
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    options: Optional[List[Any]] = None
    description: Optional[str] = None


@dataclass
class ExecutionRequest:
    model_id: str
    input: Any
    parameters: Dict[str, Any] = field(default_factory=dict)
    request_id: Optional[str] = None


@dataclass
class ExecutionResult:
    request_id: str
    model_id: str
    status: str  # "ok", "failed", "skipped", "degraded"
    output: Any = None
    error: Optional[str] = None
    resource_usage: Optional[Dict[str, Any]] = None


@dataclass
class EngineError:
    code: str
    message: str
    recoverable: bool = False
    context: Dict[str, Any] = field(default_factory=dict)
