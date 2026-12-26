"""Engine registry package.

Central registry for engine groups, models, adapters, ports and their
lifecycle status. Nothing here is a placeholder: records describe real
registrations and status transitions are explicit.
"""

from __future__ import annotations

from .model_status_service import LifecycleStatus, ModelStatusService
from .registry_service import RegistryService

__all__ = [
    "LifecycleStatus",
    "ModelStatusService",
    "RegistryService",
]
