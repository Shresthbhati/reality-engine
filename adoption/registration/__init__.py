"""Measured cross-session registration evidence (stdlib + numpy + scipy + worldgraph/adoption only)."""

from adoption.registration.errors import EvidenceStoreError, EvidenceTamperedError, PointCloudError
from adoption.registration.evidence import AlignmentSolver, MeasuredRegistration, measure_pair
from adoption.registration.pair_input import PointSource, SessionCloud
from adoption.registration.store import (
    FileRegistrationEvidenceStore,
    RegistrationEvidenceStore,
    StoredRecord,
)

__all__ = [
    "AlignmentSolver",
    "EvidenceStoreError",
    "EvidenceTamperedError",
    "FileRegistrationEvidenceStore",
    "MeasuredRegistration",
    "PointCloudError",
    "PointSource",
    "RegistrationEvidenceStore",
    "SessionCloud",
    "StoredRecord",
    "measure_pair",
]
