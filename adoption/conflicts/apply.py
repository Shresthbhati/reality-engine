"""Pure application of a complete merge plan to plain entity mappings (``{entity_id: entity-like}``).

Never mutates its inputs; every entity in the result is an independent deep copy. Deterministic, and idempotent:
applying the plan to its own result changes nothing (``add`` never overwrites an existing entity, ``replace``
re-copies the same fields, ``remove`` of an absent entity is a no-op).

Wiring (a later slice, not implemented here): a ``WorldIR`` already holds ``entities: dict[str, Entity]``, so the
caller passes ``head.entities`` and ``candidate.entities`` and writes ``result.entities`` into a copy of HEAD
(``dataclasses.replace(head, entities=result.entities)``) before storing the new version.
"""

from __future__ import annotations

import copy
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from adoption.errors import AdoptionError

from .resolve import IncompletePlanError, MergePlan
from .three_way import CP, MISSING


class PlanApplyError(AdoptionError):
    """The plan names an entity absent from the inputs it was built for (stale or mismatched inputs)."""

    code = "plan_inputs_mismatch"
    http_status = 409


@dataclass(frozen=True)
class ApplyReport:
    counts: dict[str, int]
    #: HEAD entities that were user edits, differed from the reconstruction, and were kept by explicit resolution
    preserved_user_edits: tuple[str, ...]
    entities_before: int
    entities_after: int


@dataclass(frozen=True)
class ApplyResult:
    entities: dict[str, Any]
    report: ApplyReport


def _set_field(ent: Any, field: str, src: Any) -> None:
    if field.startswith(CP):
        key = field[len(CP):]
        props = dict(ent.custom_properties or {})
        v = (src.custom_properties or {}).get(key, MISSING)
        if v is MISSING:
            props.pop(key, None)
        else:
            props[key] = copy.deepcopy(v)
        ent.custom_properties = props
    else:
        setattr(ent, field, copy.deepcopy(getattr(src, field)))


def apply_plan(head_entities: Mapping[str, Any], candidate_entities: Mapping[str, Any], plan: MergePlan) -> ApplyResult:
    if not plan.is_complete:
        raise IncompletePlanError(plan.unresolved)
    out = {k: copy.deepcopy(v) for k, v in head_entities.items()}
    counts: Counter[str] = Counter({k: 0 for k in ("add", "replace", "keep", "remove", "drop")})
    for op in plan.ops:
        counts[op.kind] += 1
        if op.kind in ("add", "replace"):
            src = candidate_entities.get(op.source_id)
            if src is None:
                raise PlanApplyError(f"candidate entity '{op.source_id}' is not in the candidate world")
            if op.kind == "add":
                if op.target_id not in out:
                    out[op.target_id] = copy.deepcopy(src)
            else:
                target = out.get(op.target_id)
                if target is None:
                    raise PlanApplyError(f"HEAD entity '{op.target_id}' is not in the HEAD world")
                for f in op.fields:
                    _set_field(target, f, src)
        elif op.kind == "remove":
            out.pop(op.target_id, None)
    kept = tuple(sorted(o.target_id for o in plan.ops if o.kind == "keep" and o.protected))
    return ApplyResult(out, ApplyReport(dict(counts), kept, len(head_entities), len(out)))
