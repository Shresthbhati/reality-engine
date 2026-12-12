"""Adoption provenance, entity lineage and evidence tracing (stdlib + worldgraph only)."""

from .attribution import Actor, attribute_plan, read_stamped, registration_basis, stamp_entity
from .evidence_trace import EvidenceTrace, evidence_for
from .lineage import EntityLineage, EntityVersion, LineageGap, LineageStep, trace_entity
from .records import SCHEMA_VERSION, AdoptionProvenance, Match, ProvenanceError, Resolution

__all__ = [
    "SCHEMA_VERSION", "Actor", "AdoptionProvenance", "EntityLineage", "EntityVersion", "EvidenceTrace",
    "LineageGap", "LineageStep", "Match", "ProvenanceError", "Resolution", "attribute_plan", "evidence_for",
    "read_stamped", "registration_basis", "stamp_entity", "trace_entity",
]
