"""Deterministic admission: given a request, a snapshot and what is already committed, decide yes or no and say why.

This is a pure function of its three arguments -- no clock, no environment, no I/O -- so the same inputs always give the
same answer and a test can enumerate the whole decision table. Every refusal names the resource and the numbers, because
"admission denied" with no numbers is a support ticket.

Order of checks is part of the contract: an impossible request (larger than the hardware) is refused on that ground
before the unknown-measurement ground, so the message points at the real problem.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .types import ResourceRequest, ResourceSnapshot


class Reason(str, Enum):
    ADMITTED = "admitted"
    RAM_EXCEEDS_TOTAL = "ram_exceeds_total"
    VRAM_EXCEEDS_TOTAL = "vram_exceeds_total"
    RAM_UNKNOWN = "ram_unknown"
    VRAM_UNKNOWN = "vram_unknown"
    RAM_INSUFFICIENT = "ram_insufficient"
    VRAM_INSUFFICIENT = "vram_insufficient"


@dataclass(frozen=True)
class AdmissionDecision:
    admitted: bool
    reason: Reason
    request: ResourceRequest
    detail: str = ""


def _gib(value: int | None) -> str:
    return "unknown" if value is None else f"{value / 1024 ** 3:.2f} GiB"


def decide(request: ResourceRequest, snapshot: ResourceSnapshot, committed: ResourceRequest) -> AdmissionDecision:
    """Admit `request` only if RAM and VRAM both provably fit.

    Unknown capacity is treated as absent, not as free: a total we never measured cannot be argued against, so the
    request is refused with an UNKNOWN reason until a caller supplies a real snapshot. Zero-byte claims on a resource
    need no measurement at all -- a CPU-only stage is not blocked by an unmeasured GPU.
    """
    if request.ram_bytes:
        if snapshot.ram_total is None:
            return AdmissionDecision(False, Reason.RAM_UNKNOWN, request,
                                     "RAM total is unmeasured; pass a real snapshot or declare the stage RAM-free")
        if request.ram_bytes > snapshot.ram_total:
            return AdmissionDecision(False, Reason.RAM_EXCEEDS_TOTAL, request,
                                     f"needs {_gib(request.ram_bytes)} RAM, machine has {_gib(snapshot.ram_total)}")
        if snapshot.ram_available is None:
            return AdmissionDecision(False, Reason.RAM_UNKNOWN, request,
                                     "RAM available is unmeasured (only the total is known)")
        free = min(snapshot.ram_available, snapshot.ram_total) - committed.ram_bytes
        if request.ram_bytes > free:
            return AdmissionDecision(False, Reason.RAM_INSUFFICIENT, request,
                                     f"needs {_gib(request.ram_bytes)} RAM, {_gib(max(free, 0))} free "
                                     f"({_gib(committed.ram_bytes)} already committed)")
    if request.vram_bytes:
        if snapshot.vram_total is None:
            return AdmissionDecision(False, Reason.VRAM_UNKNOWN, request,
                                     "VRAM total is unmeasured; a CPU-only kernel must not assume a GPU")
        if request.vram_bytes > snapshot.vram_total:
            return AdmissionDecision(False, Reason.VRAM_EXCEEDS_TOTAL, request,
                                     f"needs {_gib(request.vram_bytes)} VRAM, device has {_gib(snapshot.vram_total)}")
        if snapshot.vram_available is None:
            return AdmissionDecision(False, Reason.VRAM_UNKNOWN, request,
                                     "VRAM available is unmeasured (only the total is known)")
        free = min(snapshot.vram_available, snapshot.vram_total) - committed.vram_bytes
        if request.vram_bytes > free:
            return AdmissionDecision(False, Reason.VRAM_INSUFFICIENT, request,
                                     f"needs {_gib(request.vram_bytes)} VRAM, {_gib(max(free, 0))} free "
                                     f"({_gib(committed.vram_bytes)} already committed)")
    return AdmissionDecision(True, Reason.ADMITTED, request, "fits within measured capacity")
