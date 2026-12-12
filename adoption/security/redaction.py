"""Deterministic, idempotent scrubbing of strings headed for API errors and logs. Never raises.

REDACTED (replaced by a bracketed marker):
  * Windows drive paths, UNC paths, POSIX absolute paths under common roots (/home /Users /var /tmp /etc /opt /mnt
    /srv /root /app /data /worldstore /proc /private ...) or with 4+ segments -> ``[PATH]``; the
    ``adoption-proposals/<tenant>/<world>`` segments -> ``[ID]``
  * ``Bearer <token>``, JWTs (``eyJ...``), this repo's scoped/share tokens (``v1:``/``v2:``/``sh1:`` which embed
    tenant and user ids), ``sk-``/``pk-``/``rk-`` keys, AWS ``AKIA`` ids, GitHub ``gh?_`` tokens
  * ``key=value`` / ``key: value`` for api key, token, secret, password, authorization, cookie, credential
  * email addresses -> ``[EMAIL]``; ``tenant=`` / ``team=`` / ``user=`` / ``org=`` values -> ``[ID]``
  * hex runs of 32+ chars -> ``[HEX]``; 40+ char base64/url-safe runs containing letters and digits -> ``[SECRET]``
  * any caller-supplied literal (``extra_literals``, e.g. a foreign tenant id the caller knows) -> ``[ID]``
NOT redacted: ordinary words and ids (``wld_...``, ``adp_...``, UUID-style groups), URL routes such as
``/api/worlds/...`` (shorter than 4 segments, not under a system root), paths containing spaces beyond the first
space (``C:\\Program Files\\x`` keeps `` Files\\x``), secrets with no recognisable shape, non-ASCII look-alikes, and
literals shorter than 6 chars. Callers bound input size; no truncation is applied (it would break idempotence).
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

_ROOTS = "home|Users|users|var|tmp|etc|opt|mnt|srv|root|app|data|worldstore|proc|sys|run|media|private|usr|workspace"
_SECRET_KEYS = re.compile(r"(?i)password|passwd|secret|token|api[_-]?key|apikey|authorization|cookie|credential|private[_-]?key|signature")
_MARKERS = ("[PATH]", "[EMAIL]", "[JWT]", "[TOKEN]", "[SECRET]", "[HEX]", "[REDACTED]", "[ID]")

_PATTERNS: list[tuple[re.Pattern[str], Any]] = [
    (re.compile(r"\beyJ[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]*"), "[JWT]"),
    (re.compile(r"\b(?:v1|v2|sh1):[^\s\"']{10,}"), "[TOKEN]"),
    (re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+"), "Bearer [REDACTED]"),
    (re.compile(r"(?i)\b(api[_-]?key|token|secret|password|passwd|authorization|cookie|credential)(\s*[=:]\s*)\S+"), r"\1\2[REDACTED]"),
    (re.compile(r"\b(?:sk|pk|rk)[-_][A-Za-z0-9_-]{16,}"), "[SECRET]"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b|\bgh[pousr]_[A-Za-z0-9]{20,}"), "[SECRET]"),
    (re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}"), "[EMAIL]"),
    (re.compile(r"(?i)\b(tenant|team|user|org)(?:[_ -]?id)?(\s*[=:]\s*)['\"]?(?:\[ID\]|[^\s'\",;)\]]+)"), lambda m: f"{m.group(1)}_id=[ID]"),
    (re.compile(r"\\\\[^\s\"'<>|]+"), "[PATH]"),
    (re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/][^\s\"'<>|*?]*"), "[PATH]"),
    (re.compile(rf"(?<![\w.:/\\\]-])(?:/(?:{_ROOTS})(?:/[\w.@+~-]*)*|(?:/[\w.@+~-]+){{4,}})"), "[PATH]"),
    (re.compile(r"(adoption-proposals[\\/])[^\s\\/\"']+[\\/][^\s\\/\"']+"), r"\1[ID]/[ID]"),
    (re.compile(r"\b[0-9a-fA-F]{32,}\b"), "[HEX]"),
]
_LONG = re.compile(r"[A-Za-z0-9+/_-]{40,}={0,2}")


def _long_secret(m: re.Match[str]) -> str:
    s = m.group(0)
    return "[SECRET]" if any(c.isdigit() for c in s) and any(c.isalpha() for c in s) else s


def _text(value: Any) -> str:
    try:
        if value is None:
            return ""
        if isinstance(value, (bytes, bytearray)):
            return bytes(value).decode("utf-8", "replace")
        return value if isinstance(value, str) else str(value)
    except Exception:
        return "[REDACTED]"


def redact_error(message: Any, *, extra_literals: Iterable[str] = ()) -> str:
    """Scrub ``message`` (str, bytes, exception, None, anything). Literals apply first, longest first."""
    s = _text(message)
    try:
        lits = sorted({x for x in extra_literals if isinstance(x, str) and len(x) >= 6 and not any(x in mk for mk in _MARKERS)}, key=len, reverse=True)
    except TypeError:
        lits = []
    for lit in lits:
        s = s.replace(lit, "[ID]")
    for _ in range(6):  # patterns can expose each other's matches; iterate to a fixpoint so the result is idempotent
        before = s
        for pat, rep in _PATTERNS:
            s = pat.sub(rep, s)
        s = _LONG.sub(_long_secret, s)
        if s == before:
            break
    return s


def redact_path(path: Any) -> str:
    """Any path with a separator or drive collapses to ``[PATH]`` (plus a safe final component when it has one)."""
    s = _text(path).strip()
    if not re.search(r"[\\/]|^[A-Za-z]:", s):
        return redact_error(s)
    last = re.split(r"[\\/]", s)[-1]
    return f"[PATH]/{last}" if re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", last) and last not in (".", "..") and redact_error(last) == last else "[PATH]"


def redact_mapping(data: Any, *, extra_literals: Iterable[str] = (), _depth: int = 0, _seen: frozenset[int] = frozenset()) -> Any:
    """Recursively scrub a mapping/sequence. Values under secret-looking keys are replaced whole."""
    if _depth > 20:
        return "[REDACTED]"
    if isinstance(data, (str, bytes, bytearray)):
        return redact_error(data, extra_literals=extra_literals)
    if data is None or isinstance(data, (bool, int, float)):
        return data
    if id(data) in _seen:
        return "[REDACTED]"
    seen = _seen | {id(data)}
    try:
        if isinstance(data, dict):
            return {
                _text(k): "[REDACTED]" if _SECRET_KEYS.search(_text(k)) else redact_mapping(v, extra_literals=extra_literals, _depth=_depth + 1, _seen=seen)
                for k, v in data.items()
            }
        if isinstance(data, (list, tuple, set, frozenset)):
            items = [redact_mapping(v, extra_literals=extra_literals, _depth=_depth + 1, _seen=seen) for v in data]
            return sorted(items, key=repr) if isinstance(data, (set, frozenset)) else items
    except Exception:
        return "[REDACTED]"
    return redact_error(data, extra_literals=extra_literals)
