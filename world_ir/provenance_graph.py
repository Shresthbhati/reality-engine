"""Traceability graph over a WorldIR: evidence -> cameras -> reconstruction stages -> geometry -> entities ->
relationships, plus corrections and versions. Built ONLY from what the world records; a link that is not recorded
is not drawn, and an element with no recorded source is listed in `incomplete`, never given an invented one.

Node ids are namespaced strings:
  evidence:<id>        an image/scan/observation id (Geometry.evidence_ids, Observation ids, entity evidence_ids)
  camera:<entity id>   a SENSOR entity; linked from the evidence (image) its observations point at
  stage:<session id>   a reconstruction session/job (custom_properties["reconstruction"]["session_id"])
  geometry:<id>  entity:<id>  relationship:<source>|<kind>|<target>
  correction:<n>       metadata["user_corrections"] / ["user_decisions"] records (by position in their registry)
  version:<n>          Geometry.created_in_version (world versions the world itself stamped)
  output:<sha256>      a model or fused output of metadata["ensemble_runs"]; its inputs are evidence:sha256:<hex>

Edges point from the thing depended on to the thing derived (evidence -> geometry). `upstream(x)` = everything x
derives from; `downstream(x)` = everything derived from x (what becomes stale if x changes).
"""

from __future__ import annotations

import posixpath
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Set, Tuple

from provenance import Provenance
from world_ir.schema_v1 import EntityType
from world_ir.unknown_region import is_unknown_region

_RELATION = ("evidence_of", "camera_of", "produced_by", "derived_from", "describes", "participates", "corrected_by", "introduced_in")


def _basename(uri: str) -> str:
    return posixpath.basename(uri.replace("\\", "/")) if uri else ""


@dataclass
class ProvenanceGraph:
    nodes: Dict[str, str] = field(default_factory=dict)                     # node id -> kind
    edges: List[Tuple[str, str, str]] = field(default_factory=list)         # (source, dependent, relation)
    incomplete: List[Tuple[str, str]] = field(default_factory=list)         # (node id, what is not recorded)

    def __post_init__(self) -> None:
        self._down: Dict[str, Set[str]] = {}
        self._up: Dict[str, Set[str]] = {}
        for s, d, _ in self.edges:
            self._down.setdefault(s, set()).add(d)
            self._up.setdefault(d, set()).add(s)

    # -- traversal --------------------------------------------------------------------------------------------
    def _walk(self, start: str, table: Dict[str, Set[str]]) -> Set[str]:
        seen: Set[str] = set()
        stack = [start]
        while stack:
            for nxt in table.get(stack.pop(), ()):
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        return seen

    def upstream(self, node: str) -> Set[str]:
        return self._walk(node, self._up)

    def downstream(self, node: str) -> Set[str]:
        return self._walk(node, self._down)

    def _of_kind(self, nodes: Iterable[str], kind: str) -> List[str]:
        return sorted(n.split(":", 1)[1] for n in nodes if self.nodes.get(n) == kind)

    # -- questions the system must answer ---------------------------------------------------------------------
    def evidence_for(self, ident: str) -> List[str]:
        """Which original images/scans support this entity or geometry (transitively through lineage)."""
        return self._of_kind(self.upstream(self._resolve(ident)), "evidence")

    def cameras_for(self, ident: str) -> List[str]:
        """Cameras that contributed to it: the cameras whose recorded image is among its supporting evidence."""
        ev = self.evidence_for(ident)
        return sorted({c for e in ev for c in self._of_kind(self._down.get(f"evidence:{e}", ()), "camera")})

    def jobs_for(self, ident: str) -> List[str]:
        """Which reconstruction session(s) produced it."""
        return self._of_kind(self.upstream(self._resolve(ident)), "stage")

    def corrections_for(self, ident: str) -> List[str]:
        return self._of_kind(self.upstream(self._resolve(ident)), "correction")

    def versions_for(self, ident: str) -> List[str]:
        return self._of_kind(self.upstream(self._resolve(ident)), "version")

    def dependents_of_evidence(self, evidence_id: str) -> Dict[str, List[str]]:
        """Reverse lookup: every representation, entity and relationship derived from an evidence item."""
        down = self.downstream(f"evidence:{evidence_id}")
        return {k: self._of_kind(down, k) for k in ("camera", "geometry", "entity", "relationship", "correction")}

    def _resolve(self, ident: str) -> str:
        if ":" in ident and ident.split(":", 1)[0] in {"evidence", "camera", "stage", "geometry", "entity", "relationship", "correction", "version", "output"}:
            return ident
        for prefix in ("entity", "camera", "geometry"):
            if f"{prefix}:{ident}" in self.nodes:
                return f"{prefix}:{ident}"
        return f"entity:{ident}"

    def to_dict(self) -> dict:
        return {"nodes": dict(sorted(self.nodes.items())), "edges": sorted(self.edges), "incomplete": sorted(self.incomplete)}


def build_provenance_graph(world) -> ProvenanceGraph:
    g = ProvenanceGraph()
    seen_edges: Set[Tuple[str, str, str]] = set()

    def node(nid: str, kind: str) -> str:
        g.nodes.setdefault(nid, kind)
        return nid

    def edge(src: str, dst: str, rel: str) -> None:
        if (src, dst, rel) not in seen_edges:
            seen_edges.add((src, dst, rel))
            g.edges.append((src, dst, rel))

    def stage_of(props: dict):
        trace = props.get("reconstruction") if isinstance(props, dict) else None
        return trace.get("session_id") if isinstance(trace, dict) and trace.get("session_id") else None

    for gid in sorted(world.geometries):
        geom = world.geometries[gid]
        gn = node(f"geometry:{gid}", "geometry")
        for ev in geom.evidence_ids:
            edge(node(f"evidence:{ev}", "evidence"), gn, "evidence_of")
        for ob in geom.observations:
            edge(node(f"evidence:{_basename(ob.data_uri) or ob.id}", "evidence"), gn, "evidence_of")
        if geom.derived_from:
            if geom.derived_from in world.geometries:
                edge(node(f"geometry:{geom.derived_from}", "geometry"), gn, "derived_from")
            else:
                g.incomplete.append((gn, f"derived_from {geom.derived_from!r} is not in the world"))
        if geom.created_in_version is not None:
            edge(node(f"version:{geom.created_in_version}", "version"), gn, "introduced_in")

    for eid in sorted(world.entities):
        e = world.entities[eid]
        props = e.custom_properties if isinstance(e.custom_properties, dict) else {}
        en = node(f"entity:{eid}", "camera" if e.type is EntityType.SENSOR else "entity")
        # an entity keyed under both namespaces is not needed: camera ids live under camera:, entities under entity:
        if e.type is EntityType.SENSOR:
            g.nodes.pop(en, None)
            en = node(f"camera:{eid}", "camera")
        sources = 0
        for ob in e.observations:
            src = _basename(ob.data_uri) or ob.id
            edge(node(f"evidence:{src}", "evidence"), en, "camera_of" if e.type is EntityType.SENSOR else "evidence_of")
            sources += 1
        for ev in list(props.get("evidence_ids") or ()) + list(props.get("observation_ids") or ()):
            edge(node(f"evidence:{ev}", "evidence"), en, "evidence_of")
            sources += 1
        session = stage_of(props)
        if session:
            edge(node(f"stage:{session}", "stage"), en, "produced_by")
            sources += 1
        for gid in e.geometry_ids:
            if gid in world.geometries:
                edge(f"geometry:{gid}", en, "describes")
                sources += 1 if world.geometries[gid].evidence_ids or world.geometries[gid].observations else 0
            else:
                g.incomplete.append((en, f"references geometry {gid!r} that is not in the world"))
        for host in props.get("derived_from_entity_ids") or ():
            if host in world.entities:
                edge(f"entity:{host}" if world.entities[host].type is not EntityType.SENSOR else f"camera:{host}", en, "derived_from")
                sources += 1
        for r in e.relationships:
            if r.target_id in world.entities:
                rn = node(f"relationship:{eid}|{r.kind.value}|{r.target_id}", "relationship")
                edge(en, rn, "participates")
                tgt = world.entities[r.target_id]
                edge(f"camera:{r.target_id}" if tgt.type is EntityType.SENSOR else f"entity:{r.target_id}", rn, "participates")
        if (sources == 0 and not is_unknown_region(e) and e.provenance is not Provenance.GENERATED
                and e.type is not EntityType.SENSOR):
            g.incomplete.append((en, "no evidence, session or evidenced geometry is recorded for this entity"))
        if e.type is EntityType.SENSOR and not e.observations:
            g.incomplete.append((en, "camera has no recorded image"))

    for _, run in sorted((world.metadata.get("ensemble_runs") or {}).items()):
        for m in run["members"]:
            out = node(f"output:{m['output_sha256']}", "output")
            for sha in m["input_sha256"]:
                edge(node(f"evidence:sha256:{sha}", "evidence"), out, "evidence_of")
        if "fused" in run:
            out = node(f"output:{run['fused']['output_sha256']}", "output")
            for sha in run["fused"]["member_output_sha256"]:
                edge(f"output:{sha}", out, "derived_from")
    for i, rec in enumerate(world.metadata.get("user_corrections") or []):
        _correction(world, g, node, edge, f"correction:{i}", rec, "corrected_by")
    for i, rec in enumerate(world.metadata.get("user_decisions") or []):
        _correction(world, g, node, edge, f"correction:d{i}", rec, "corrected_by")
    g.__post_init__()
    return g


def _correction(world, g, node, edge, cid, rec, rel) -> None:
    if not isinstance(rec, dict):
        return
    cn = node(cid, "correction")
    ids = [rec.get("entity_id"), *(rec.get("entity_ids") or []), *(rec.get("source_ids") or []), rec.get("result_id")]
    linked = False
    for eid in ids:
        if eid and eid in world.entities:
            edge(cn, f"entity:{eid}" if world.entities[eid].type is not EntityType.SENSOR else f"camera:{eid}", rel)
            linked = True
    if not linked:
        g.incomplete.append((cn, "correction names no entity that exists in this world"))
