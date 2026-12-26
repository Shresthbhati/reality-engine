"""Version and compatibility contracts for the Reality Engine adapter ecosystem."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SchemaVersion:
    major: int
    minor: int
    patch: int

    def __str__(self) -> str:
        return f"{self.major}.{self.minor}.{self.patch}"

    @classmethod
    def parse(cls, value: str) -> "SchemaVersion":
        parts = value.strip().split(".")
        if len(parts) != 3:
            raise ValueError(f"invalid schema version: {value!r}")
        return cls(int(parts[0]), int(parts[1]), int(parts[2]))

    def is_compatible_with(self, other: "SchemaVersion") -> bool:
        """Major versions must match; minor must be <= the other's minor."""
        return self.major == other.major and self.minor <= other.minor


CURRENT_SCHEMA_VERSION = SchemaVersion(1, 0, 0)
