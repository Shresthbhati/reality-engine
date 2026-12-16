"""Typed errors for measured registration evidence (extends adoption.errors; that file is not edited)."""

from __future__ import annotations

from adoption.errors import AdoptionError


class PointCloudError(AdoptionError):
    """A session point cloud is unusable (empty, too small, non-finite, wrong shape)."""

    code = "invalid_point_cloud"
    http_status = 422


class EvidenceStoreError(AdoptionError):
    """The evidence store was given an unusable key or could not complete a write."""

    code = "evidence_store_error"
    http_status = 500


class EvidenceTamperedError(EvidenceStoreError):
    """A stored record's bytes do not hash to its record id (or it names a different pair)."""

    code = "evidence_tampered"
    http_status = 500
