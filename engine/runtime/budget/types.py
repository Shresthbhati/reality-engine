"""Typed resource quantities for the runtime budget kernel.

Two rules shape every type here:

* A measurement that was never taken is ``None`` -- UNKNOWN. It is never 0 and never "lots of room". A caller that asks
  for a decision against an unknown capacity gets a refusal with an UNKNOWN reason, not an optimistic admission.
* Bytes are plain ``int`` (never ``float``, never ``bool``): a fractional byte is a unit error, and ``True`` silently
  meaning 1 byte has caused real over-allocation bugs.
"""

from __future__ import annotations

from dataclasses import dataclass

_OOM_LIMIT_GUESS = 1 << 62  # a request this large is a unit error far before it is a real allocation


def _as_bytes(value: object, field: str, *, allow_zero: bool = True) -> int:
    """A non-negative int number of bytes; refuses bool, float and negatives by name."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field} must be an int number of bytes, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{field} must be >= 0, got {value}")
    if not allow_zero and value == 0:
        raise ValueError(f"{field} must be > 0")
    if value > _OOM_LIMIT_GUESS:
        raise ValueError(f"{field} = {value} bytes is not a plausible quantity")
    return value


@dataclass(frozen=True)
class ResourceRequest:
    """What one unit of work needs at peak, in bytes. Absent means zero: a CPU-only stage has no VRAM claim."""

    ram_bytes: int = 0
    vram_bytes: int = 0

    def __post_init__(self) -> None:
        _as_bytes(self.ram_bytes, "ram_bytes")
        _as_bytes(self.vram_bytes, "vram_bytes")

    @property
    def is_empty(self) -> bool:
        return self.ram_bytes == 0 and self.vram_bytes == 0

    def __add__(self, other: ResourceRequest) -> ResourceRequest:
        if not isinstance(other, ResourceRequest):
            return NotImplemented
        return ResourceRequest(self.ram_bytes + other.ram_bytes, self.vram_bytes + other.vram_bytes)

    def __sub__(self, other: ResourceRequest) -> ResourceRequest:
        if not isinstance(other, ResourceRequest):
            return NotImplemented
        return ResourceRequest(max(0, self.ram_bytes - other.ram_bytes), max(0, self.vram_bytes - other.vram_bytes))


@dataclass(frozen=True)
class ResourceSnapshot:
    """A measurement of capacity at one instant. ``None`` fields are unknown, not free.

    ``*_available`` is what the machine reports as usable now (after the OS and other tenants); ``*_total`` is the
    hardware limit. A kernel that only knows the total can still refuse an impossible request, and must still refuse to
    over-commit -- it just cannot promise free space it never measured.
    """

    ram_total: int | None = None
    ram_available: int | None = None
    vram_total: int | None = None
    vram_available: int | None = None

    def __post_init__(self) -> None:
        for field in ("ram_total", "ram_available", "vram_total", "vram_available"):
            value = getattr(self, field)
            if value is not None:
                _as_bytes(value, field)

    @classmethod
    def unknown(cls) -> ResourceSnapshot:
        return cls()

    @property
    def has_ram(self) -> bool:
        return self.ram_total is not None

    @property
    def has_vram(self) -> bool:
        return self.vram_total is not None


@dataclass(frozen=True)
class Reservation:
    """One admitted claim against the ledger. ``id`` is assigned by the ledger and is unique per process run."""

    id: int
    holder: str
    request: ResourceRequest
    reason: str = "admitted"
