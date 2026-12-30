"""
Structured JSON logging system (spec sec 82-83, SYSTEMS_DESIGN.md).

All logs are JSON objects with timestamp, level, module, message, context,
and an optional correlation_id that threads through ingestion, reconstruction,
persistence and export so a single job's events can be traced end to end.

No plaintext output by default—ensures machine-readable diagnostics.
Sensitive uploaded data (filenames, paths, payloads containing PII) is
sanitized before it ever reaches a log line.

Usage:
    logger = get_logger("engine.physics.rigid")
    logger.info("Body integrated", context={"body_id": "sphere_1"})
    with correlation_id("job_abc"):
        logger.info("Stage started", context={"stage": "reconstruct"})
"""

from __future__ import annotations

import json
import re
import sys
from contextvars import ContextVar
from dataclasses import dataclass, asdict, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Optional, Any
from threading import Lock


class LogLevel(str, Enum):
    """Logging severity levels."""
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"

    def numeric_level(self) -> int:
        """Return numeric severity for filtering."""
        levels = {
            LogLevel.DEBUG: 10,
            LogLevel.INFO: 20,
            LogLevel.WARNING: 30,
            LogLevel.ERROR: 40,
            LogLevel.CRITICAL: 50,
        }
        return levels[self]


#: Correlation ID propagated across ingestion, reconstruction, persistence,
#: and export boundaries so every log line for one job carries the same id.
_correlation_id: ContextVar[Optional[str]] = ContextVar("correlation_id", default=None)


def set_correlation_id(correlation_id: Optional[str]) -> None:
    """Bind a correlation ID to the current async/sync context."""
    _correlation_id.set(correlation_id)


def get_correlation_id() -> Optional[str]:
    """Return the correlation ID bound to the current context, if any."""
    return _correlation_id.get()


def clear_correlation_id() -> None:
    """Clear the correlation ID from the current context."""
    _correlation_id.set(None)


class correlation_id:
    """Context manager that binds a correlation ID for the duration of a block.

    Usage:
        with correlation_id("job_abc"):
            logger.info("Stage started")
    """

    def __init__(self, cid: Optional[str]):
        self.cid = cid
        self._token = None

    def __enter__(self):
        self._token = _correlation_id.set(self.cid)
        return self

    def __exit__(self, *exc):
        if self._token is not None:
            _correlation_id.reset(self._token)


# Keys that may carry uploaded filenames, filesystem paths, or user data that
# must never appear in logs. When a context dict contains these, the value is
# replaced with a redacted placeholder. Word boundaries avoid redacting
# unrelated keys that merely contain a sensitive substring (e.g. "normal_key").
_SENSITIVE_KEYS = re.compile(
    r"\b(filename|file_name|files|filepath|file_path|path|artifact_uri|"
    r"upload_id|session_id|evidence_id|world_id|job_id|entity_id|checksum|"
r"sha256|token|api_key|access_key|secret_key|private_key|\bkey\b|password|"
r"email|full_name|owner_id|user_id|secret)\b",
    re.IGNORECASE,
)


def _sanitize_value(key: str, value: Any) -> Any:
    """Redact a single context value if its key is sensitive."""
    if _SENSITIVE_KEYS.search(key or ""):
        if isinstance(value, str) and value:
            return f"<redacted:{len(value)} chars>"
        if isinstance(value, list):
            return [f"<redacted:{len(str(v))} chars>" if isinstance(v, str) else v for v in value]
        return "<redacted>"
    if isinstance(value, dict):
        return sanitize_context(value)
    if isinstance(value, list):
        return [_sanitize_value("", v) for v in value]
    return value


def sanitize_context(context: Optional[dict]) -> Optional[dict]:
    """Return a copy of ``context`` with sensitive values redacted.

    Never raises: a context that cannot be serialized is replaced with a
    placeholder so logging never fails because of the data it is asked to log.
    """
    if context is None:
        return None
    try:
        return {k: _sanitize_value(k, v) for k, v in context.items()}
    except Exception:
        return {"_context": "<redacted: unsanitizable>"}


@dataclass
class LogEntry:
    """A single structured log entry."""
    timestamp: str  # ISO 8601 format
    level: str
    module: str
    message: str
    context: Optional[dict] = None
    correlation_id: Optional[str] = None

    def to_json(self) -> str:
        """Serialize to JSON."""
        data = asdict(self)
        return json.dumps(data, separators=(',', ': '))


@dataclass
class MetricEntry:
    """A single structured metric entry."""
    timestamp: str
    metric: str
    value: float
    unit: str
    context: Optional[dict] = None
    correlation_id: Optional[str] = None

    def to_json(self) -> str:
        data = asdict(self)
        return json.dumps(data, separators=(',', ': '))


class Logger:
    """Structured JSON logger for a module."""

    def __init__(self, name: str, min_level: LogLevel = LogLevel.INFO, output_file: Optional[Path] = None):
        self.name = name
        self.min_level = min_level
        self.output_file = output_file
        self._lock = Lock()

    def debug(self, msg: str, context: Optional[dict] = None) -> None:
        self._log(LogLevel.DEBUG, msg, context)

    def info(self, msg: str, context: Optional[dict] = None) -> None:
        self._log(LogLevel.INFO, msg, context)

    def warning(self, msg: str, context: Optional[dict] = None) -> None:
        self._log(LogLevel.WARNING, msg, context)

    def error(self, msg: str, context: Optional[dict] = None) -> None:
        self._log(LogLevel.ERROR, msg, context)

    def critical(self, msg: str, context: Optional[dict] = None) -> None:
        self._log(LogLevel.CRITICAL, msg, context)

    def metric(self, metric: str, value: float, unit: str, context: Optional[dict] = None) -> None:
        """Emit a structured metric as a log line at INFO level."""
        entry = MetricEntry(
            timestamp=datetime.now(timezone.utc).isoformat() + "Z",
            metric=metric,
            value=value,
            unit=unit,
            context=sanitize_context(context),
            correlation_id=get_correlation_id(),
        )
        self._write(entry.to_json())

    def _log(self, level: LogLevel, msg: str, context: Optional[dict] = None) -> None:
        """Internal logging method with level filtering."""
        if level.numeric_level() < self.min_level.numeric_level():
            return

        entry = LogEntry(
            timestamp=datetime.now(timezone.utc).isoformat() + "Z",
            level=level.value,
            module=self.name,
            message=msg,
            context=sanitize_context(context),
            correlation_id=get_correlation_id(),
        )

        with self._lock:
            json_str = entry.to_json()
            if self.output_file:
                with open(self.output_file, "a") as f:
                    f.write(json_str + "\n")
            else:
                print(json_str, file=sys.stdout)

    def _write(self, json_str: str) -> None:
        with self._lock:
            if self.output_file:
                with open(self.output_file, "a") as f:
                    f.write(json_str + "\n")
            else:
                print(json_str, file=sys.stdout)


# Global logger instances (lazy-loaded)
_loggers: dict[str, Logger] = {}
_logger_lock = Lock()


def get_logger(name: str, min_level: LogLevel = LogLevel.INFO, output_file: Optional[Path] = None) -> Logger:
    """Get or create a logger for a module."""
    global _loggers
    with _logger_lock:
        if name not in _loggers:
            _loggers[name] = Logger(name, min_level=min_level, output_file=output_file)
        return _loggers[name]


def set_global_log_level(level: LogLevel) -> None:
    """Set minimum log level for all existing loggers."""
    with _logger_lock:
        for logger in _loggers.values():
            logger.min_level = level


def clear_loggers() -> None:
    """Clear all cached logger instances (useful for testing)."""
    global _loggers
    with _logger_lock:
        _loggers.clear()


@dataclass
class Diagnostics:
    """Physics simulation diagnostics bundle."""
    nan_count: int = 0
    inf_count: int = 0
    solver_iterations: int = 0
    energy_kinetic: float = 0.0
    energy_potential: float = 0.0
    contacts_resolved: int = 0
    warnings: list[str] = None
    timing_us: dict[str, int] = None

    def __post_init__(self):
        if self.warnings is None:
            self.warnings = []
        if self.timing_us is None:
            self.timing_us = {}

    def has_issues(self) -> bool:
        return self.nan_count > 0 or self.inf_count > 0 or len(self.warnings) > 0

    def log_to(self, logger: Logger, tick: int) -> None:
        """Write diagnostics to logger."""
        if self.nan_count > 0 or self.inf_count > 0:
            logger.error(
                "NaN/Inf detected in physics state",
                context={
                    "tick": tick,
                    "nan_count": self.nan_count,
                    "inf_count": self.inf_count,
                }
            )

        if len(self.warnings) > 0:
            logger.warning(
                "Physics solver warnings",
                context={
                    "tick": tick,
                    "warnings": self.warnings,
                }
            )

        if self.solver_iterations > 0:
            logger.debug(
                "Physics step complete",
                context={
                    "tick": tick,
                    "solver_iterations": self.solver_iterations,
                    "contacts_resolved": self.contacts_resolved,
                    "energy_kinetic_j": self.energy_kinetic,
                    "energy_potential_j": self.energy_potential,
                    "timing_us": self.timing_us,
                }
            )
