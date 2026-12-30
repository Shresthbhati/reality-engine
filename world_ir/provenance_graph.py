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

import hashlib
import posixpath
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any, Dict, List, Set, Tuple

from provenance import Provenance
from world_ir.schema_v1 import EntityType
from world_ir.unknown_region import is_unknown_region

_RELATION = (
    "evidence_of",
    "camera_of",
    "produced_by",
    "derived_from",
    "describes",
    "participates",
    "corrected_by",
    "introduced_in",
)

_DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")

ARTIFACT_KINDS = frozenset(
    {
        "image",
        "video",
        "point_cloud",
        "mesh",
        "pointcloud",
        "export",
        "observation",
        "fused_output",
    }
)

PIPELINE_STEPS = frozenset(
    {
        "ingestion",
        "normalization",
        "feature_extraction",
        "reconstruction",
        "validation",
        "version",
        "export",
    }
)


def _basename(uri: str) -> str:
    return posixpath.basename(uri.replace("\\", "/")) if uri else ""


@dataclass
class ProvenanceGraph:
    nodes: Dict[str, str] = field(default_factory=dict)  # node id -> kind
    edges: List[Tuple[str, str, str]] = field(default_factory=list)  # (source, dependent, relation)
    incomplete: List[Tuple[str, str]] = field(
        default_factory=list
    )  # (node id, what is not recorded)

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
        return sorted(
            {c for e in ev for c in self._of_kind(self._down.get(f"evidence:{e}", ()), "camera")}
        )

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
        return {
            k: self._of_kind(down, k)
            for k in ("camera", "geometry", "entity", "relationship", "correction")
        }

    def _resolve(self, ident: str) -> str:
        if ":" in ident and ident.split(":", 1)[0] in {
            "evidence",
            "camera",
            "stage",
            "geometry",
            "entity",
            "relationship",
            "correction",
            "version",
            "output",
        }:
            return ident
        for prefix in ("entity", "camera", "geometry"):
            if f"{prefix}:{ident}" in self.nodes:
                return f"{prefix}:{ident}"
        return f"entity:{ident}"

    def to_dict(self) -> dict:
        return {
            "nodes": dict(sorted(self.nodes.items())),
            "edges": sorted(self.edges),
            "incomplete": sorted(self.incomplete),
        }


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
        return (
            trace.get("session_id") if isinstance(trace, dict) and trace.get("session_id") else None
        )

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
            edge(
                node(f"evidence:{src}", "evidence"),
                en,
                "camera_of" if e.type is EntityType.SENSOR else "evidence_of",
            )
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
                sources += (
                    1
                    if world.geometries[gid].evidence_ids or world.geometries[gid].observations
                    else 0
                )
            else:
                g.incomplete.append((en, f"references geometry {gid!r} that is not in the world"))
        for host in props.get("derived_from_entity_ids") or ():
            if host in world.entities:
                edge(
                    f"entity:{host}"
                    if world.entities[host].type is not EntityType.SENSOR
                    else f"camera:{host}",
                    en,
                    "derived_from",
                )
                sources += 1
        for r in e.relationships:
            if r.target_id in world.entities:
                rn = node(f"relationship:{eid}|{r.kind.value}|{r.target_id}", "relationship")
                edge(en, rn, "participates")
                tgt = world.entities[r.target_id]
                edge(
                    f"camera:{r.target_id}"
                    if tgt.type is EntityType.SENSOR
                    else f"entity:{r.target_id}",
                    rn,
                    "participates",
                )
        if (
            sources == 0
            and not is_unknown_region(e)
            and e.provenance is not Provenance.GENERATED
            and e.type is not EntityType.SENSOR
        ):
            g.incomplete.append(
                (en, "no evidence, session or evidenced geometry is recorded for this entity")
            )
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
    ids = [
        rec.get("entity_id"),
        *(rec.get("entity_ids") or []),
        *(rec.get("source_ids") or []),
        rec.get("result_id"),
    ]
    linked = False
    for eid in ids:
        if eid and eid in world.entities:
            edge(
                cn,
                f"entity:{eid}"
                if world.entities[eid].type is not EntityType.SENSOR
                else f"camera:{eid}",
                rel,
            )
            linked = True
    if not linked:
        g.incomplete.append((cn, "correction names no entity that exists in this world"))


# ------------------------------------------------------------------ artifact identity + transformation history


def artifact_ref_for_bytes(data: bytes, kind: str, source_uri: str = "") -> ArtifactRef:
    """Content-addressed reference to one artifact's bytes.

    ``sha256`` is the content hash and ``size_bytes`` the byte length; identical
    bytes always yield one ref (dedup across sessions), different bytes never
    collide on the hash part. ``uri`` is ``artifact://<sha256>`` so any
    content-addressed store (``world_ir/artifact_store``) can resolve it.
    """
    digest = hashlib.sha256(data).hexdigest()
    return ArtifactRef(
        kind=kind,
        sha256=digest,
        size_bytes=len(data),
        uri=f"artifact://{digest}",
        source_uri=source_uri,
    )


@dataclass(frozen=True)
class ArtifactRef:
    """Content-addressed reference to one artifact, captured or derived.

    ``sha256`` is the content hash of the artifact's bytes; ``size_bytes`` is its
    byte length. ``uri`` resolves the bytes in a content-addressed store
    (``artifact://<sha256>``). ``source_uri`` names the original captured file
    (image/video/point cloud) this artifact derives from -- empty for a raw
    capture. Two artifacts with identical bytes share one ref.
    """

    kind: str
    sha256: str
    size_bytes: int
    uri: str = ""
    source_uri: str = ""

    def __post_init__(self) -> None:
        if self.kind not in ARTIFACT_KINDS:
            raise ValueError(
                f"unknown artifact kind {self.kind!r}; allowed: {sorted(ARTIFACT_KINDS)}"
            )
        if not _DIGEST_RE.match(self.sha256):
            raise ValueError(f"sha256 must be 64 lowercase hex chars, got {self.sha256!r}")
        if not isinstance(self.size_bytes, int) or self.size_bytes < 0:
            raise ValueError(f"size_bytes must be a non-negative int, got {self.size_bytes!r}")

    def content_key(self) -> str:
        """Dedup key: the content hash itself (content-addressed identity)."""
        return self.sha256

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
            "uri": self.uri,
            "source_uri": self.source_uri,
        }

    @staticmethod
    def from_dict(data: dict) -> ArtifactRef:
        return ArtifactRef(
            kind=data["kind"],
            sha256=data["sha256"],
            size_bytes=int(data["size_bytes"]),
            uri=data.get("uri", ""),
            source_uri=data.get("source_uri", ""),
        )


@dataclass
class TransformationRecord:
    """One pipeline step: source artifacts -> derived artifact.

    Records *how* a derived artifact was produced: which pipeline step, which
    algorithm and model version, which source artifacts fed it, when it ran,
    what processing metadata governed it, and how its confidence was obtained.
    Nothing here is invented: a transformation with no measured confidence
    records ``confidence_provenance="none"`` rather than fabricating a value.
    """

    transformation_id: str
    pipeline_step: str
    algorithm: str
    model_version: str
    source_artifact_refs: tuple[ArtifactRef, ...]
    derived_artifact_ref: ArtifactRef
    timestamp: float = 0.0
    processing_metadata: dict = field(default_factory=dict)
    confidence_provenance: str = "none"
    notes: str = ""

    def __post_init__(self) -> None:
        if self.pipeline_step not in PIPELINE_STEPS:
            raise ValueError(
                f"unknown pipeline step {self.pipeline_step!r}; allowed: {sorted(PIPELINE_STEPS)}"
            )
        if not self.algorithm:
            raise ValueError(
                "algorithm must name the producer (e.g. 'colmap_sfm', 'evidence_fusion')"
            )
        if not isinstance(self.timestamp, (int, float)) or not self.timestamp >= 0:
            raise ValueError(f"timestamp must be a non-negative number, got {self.timestamp!r}")
        if self.confidence_provenance not in ("measured", "propagated", "calibrated", "none"):
            raise ValueError(
                f"confidence_provenance must be measured/propagated/calibrated/none, got {self.confidence_provenance!r}"
            )
        object.__setattr__(self, "source_artifact_refs", tuple(self.source_artifact_refs))

    def to_dict(self) -> dict:
        return {
            "transformation_id": self.transformation_id,
            "pipeline_step": self.pipeline_step,
            "algorithm": self.algorithm,
            "model_version": self.model_version,
            "source_artifact_refs": [r.to_dict() for r in self.source_artifact_refs],
            "derived_artifact_ref": self.derived_artifact_ref.to_dict(),
            "timestamp": float(self.timestamp),
            "processing_metadata": dict(self.processing_metadata),
            "confidence_provenance": self.confidence_provenance,
            "notes": self.notes,
        }

    @staticmethod
    def from_dict(data: dict) -> TransformationRecord:
        return TransformationRecord(
            transformation_id=data["transformation_id"],
            pipeline_step=data["pipeline_step"],
            algorithm=data["algorithm"],
            model_version=data["model_version"],
            source_artifact_refs=tuple(
                ArtifactRef.from_dict(r) for r in data.get("source_artifact_refs", [])
            ),
            derived_artifact_ref=ArtifactRef.from_dict(data["derived_artifact_ref"]),
            timestamp=float(data.get("timestamp", 0.0)),
            processing_metadata=dict(data.get("processing_metadata", {})),
            confidence_provenance=data.get("confidence_provenance", "none"),
            notes=data.get("notes", ""),
        )


class ProvenanceArtifactRegistry:
    """Deterministic registry of artifact refs + transformation records.

    Stored in ``world.metadata["provenance_artifacts"]`` so it round-trips
    through WorldIR serialization and survives version creation, restart and
    export. Content-addressed: the same bytes register under one key; a
    re-ingest of identical bytes resolves to the existing ref.
    """

    def __init__(self) -> None:
        self.artifacts: Dict[str, ArtifactRef] = {}  # sha256 -> ArtifactRef
        self.transformations: List[TransformationRecord] = []
        self._derived_from_source: Dict[str, List[str]] = {}  # source sha256 -> derived sha256s
        self._transformations_for_derived: Dict[
            str, List[str]
        ] = {}  # derived sha256 -> transformation ids

    # ---------------------------------------------------------------- registration

    def register_artifact(self, ref: ArtifactRef) -> str:
        """Register one artifact, returning its content key (sha256).

        Identical bytes already registered resolve to the existing ref; the
        passed ref is otherwise stored. Idempotent by content.
        """
        key = ref.content_key()
        existing = self.artifacts.get(key)
        if existing is not None:
            return key
        self.artifacts[key] = ref
        return key

    def record_transformation(self, rec: TransformationRecord) -> None:
        """Record one transformation step, linking its sources to its output."""
        self.transformations.append(rec)
        out_key = rec.derived_artifact_ref.content_key()
        self._transformations_for_derived.setdefault(out_key, []).append(rec.transformation_id)
        for src in rec.source_artifact_refs:
            src_key = src.content_key()
            self._derived_from_source.setdefault(src_key, []).append(out_key)
            self.register_artifact(src)
        self.register_artifact(rec.derived_artifact_ref)

    # ---------------------------------------------------------------- queries

    def artifact(self, sha256: str) -> ArtifactRef | None:
        return self.artifacts.get(sha256)

    def all_artifacts(self) -> List[ArtifactRef]:
        return [self.artifacts[k] for k in sorted(self.artifacts)]

    def artifacts_for_source(self, source_uri: str) -> List[ArtifactRef]:
        """Every derived artifact whose ``source_uri`` names this captured file,
        or that a transformation consumed this source (by source_uri) to produce."""
        out: List[ArtifactRef] = []
        seen: Set[str] = set()
        for ref in self.all_artifacts():
            if ref.source_uri == source_uri and ref.sha256 not in seen:
                seen.add(ref.sha256)
                out.append(ref)
        for rec in self.transformations:
            if any(s.source_uri == source_uri for s in rec.source_artifact_refs):
                ref = rec.derived_artifact_ref
                if ref.sha256 not in seen:
                    seen.add(ref.sha256)
                    out.append(ref)
        return out

    def derived_from(self, source_uri: str) -> List[ArtifactRef]:
        """Alias of ``artifacts_for_source``: artifacts derived from one source."""
        return self.artifacts_for_source(source_uri)

    def sources_of(self, derived_sha256: str) -> List[ArtifactRef]:
        """Every source artifact that fed one derived artifact."""
        out: List[ArtifactRef] = []
        for rec in self.transformations:
            if rec.derived_artifact_ref.sha256 == derived_sha256:
                out.extend(rec.source_artifact_refs)
        # dedup by sha256, deterministic order
        seen: Set[str] = set()
        unique: List[ArtifactRef] = []
        for ref in out:
            if ref.sha256 not in seen:
                seen.add(ref.sha256)
                unique.append(ref)
        return unique

    def transformations_for(self, artifact_sha256: str) -> List[TransformationRecord]:
        """Every transformation that produced (or consumed) one artifact."""
        out: List[TransformationRecord] = []
        for rec in self.transformations:
            if rec.derived_artifact_ref.sha256 == artifact_sha256:
                out.append(rec)
            elif any(r.sha256 == artifact_sha256 for r in rec.source_artifact_refs):
                out.append(rec)
        return out

    def transformations_by_step(self, pipeline_step: str) -> List[TransformationRecord]:
        return [r for r in self.transformations if r.pipeline_step == pipeline_step]

    # ---------------------------------------------------------------- serialisation

    def to_dict(self) -> dict:
        return {
            "format_version": 1,
            "artifacts": {k: v.to_dict() for k, v in sorted(self.artifacts.items())},
            "transformations": [t.to_dict() for t in self.transformations],
        }

    @staticmethod
    def from_dict(data: dict) -> ProvenanceArtifactRegistry:
        if data.get("format_version") != 1:
            raise ValueError(
                f"Unsupported ProvenanceArtifactRegistry format version: {data.get('format_version')}"
            )
        reg = ProvenanceArtifactRegistry()
        for k, v in data.get("artifacts", {}).items():
            reg.artifacts[k] = ArtifactRef.from_dict(v)
        for t in data.get("transformations", []):
            rec = TransformationRecord.from_dict(t)
            reg.transformations.append(rec)
            out_key = rec.derived_artifact_ref.sha256
            reg._transformations_for_derived.setdefault(out_key, []).append(rec.transformation_id)
            for src in rec.source_artifact_refs:
                reg._derived_from_source.setdefault(src.sha256, []).append(out_key)
        return reg


# ------------------------------------------------------------------ graph integration


def _artifact_node(sha256: str) -> str:
    return f"artifact:{sha256}"


def _transformation_node(transformation_id: str) -> str:
    return f"transformation:{transformation_id}"


def attach_artifacts_to_graph(g: ProvenanceGraph, registry: ProvenanceArtifactRegistry) -> None:
    """Add artifact nodes and source->derived transformation edges to a graph.

    Additive: existing nodes/edges are untouched. Every artifact becomes an
    ``artifact:<sha256>`` node; every transformation becomes a
    ``transformation:<id>`` node with ``consumed_by`` edges from its sources and
    a ``produced_by`` edge to its output, plus a direct
    ``artifact:<src> -> artifact:<derived>`` ``derived_from`` edge so the
    source->derived relationship is queryable without walking transformations.
    """
    seen_edges: Set[Tuple[str, str, str]] = set()

    def edge(src: str, dst: str, rel: str) -> None:
        if (src, dst, rel) not in seen_edges:
            seen_edges.add((src, dst, rel))
            g.edges.append((src, dst, rel))

    for ref in registry.all_artifacts():
        g.nodes.setdefault(_artifact_node(ref.sha256), ref.kind)

    for rec in registry.transformations:
        out = _artifact_node(rec.derived_artifact_ref.sha256)
        g.nodes.setdefault(out, rec.derived_artifact_ref.kind)
        tn = _transformation_node(rec.transformation_id)
        g.nodes.setdefault(tn, "transformation")
        edge(tn, out, "produced_by")
        for src in rec.source_artifact_refs:
            sn = _artifact_node(src.sha256)
            edge(sn, tn, "consumed_by")
            edge(sn, out, "derived_from")


def persist_registry_to_world(world: Any, registry: ProvenanceArtifactRegistry) -> None:
    """Persist the artifact registry + transformation history onto ``world``.

    Written to ``world.metadata["provenance_artifacts"]`` so it round-trips
    through ``WorldIR.to_dict()/from_dict`` and survives version creation,
    restart and export.
    """
    world.metadata["provenance_artifacts"] = registry.to_dict()


def restore_registry_from_world(world: Any) -> ProvenanceArtifactRegistry:
    """Restore the artifact registry + transformation history from ``world``.

    Returns an empty registry when none was persisted (never invents one).
    """
    data = (getattr(world, "metadata", None) or {}).get("provenance_artifacts")
    if not data:
        return ProvenanceArtifactRegistry()
    return ProvenanceArtifactRegistry.from_dict(data)


def build_artifact_registry(world: Any) -> ProvenanceArtifactRegistry:
    """Build an artifact registry from everything the world already records.

    Captures geometries with ``data_hash`` (meshes/point clouds), observations
    with ``data_hash``, and ensemble-run outputs as content-addressed artifacts,
    each tagged with the pipeline step that produced it and the engine/model
    that produced it. No bytes are read or invented -- only what the world
    already hashes.
    """
    reg = ProvenanceArtifactRegistry()
    _HASH_RE = _DIGEST_RE

    for geom in (getattr(world, "geometries", None) or {}).values():
        digest = getattr(geom, "data_hash", "") or ""
        if digest and _HASH_RE.match(digest):
            kind = (
                "mesh"
                if getattr(getattr(geom, "type", None), "value", None) == "mesh"
                else "pointcloud"
            )
            ref = ArtifactRef(
                kind=kind,
                sha256=digest,
                size_bytes=0,
                uri=f"artifact://{digest}",
                source_uri=geom.data_uri,
            )
            reg.register_artifact(ref)
            step = "reconstruction" if geom.created_in_version is not None else "normalization"
            rec = TransformationRecord(
                transformation_id=f"xform-geom-{geom.id}",
                pipeline_step=step,
                algorithm="world_ir_build",
                model_version="v1",
                source_artifact_refs=(),
                derived_artifact_ref=ref,
                timestamp=0.0,
                processing_metadata={
                    "evidence_ids": list(geom.evidence_ids),
                    "derived_from": geom.derived_from,
                },
                confidence_provenance="none",
            )
            reg.record_transformation(rec)

    for obs in (getattr(world, "observations", None) or {}).values():
        digest = getattr(obs, "data_hash", "") or ""
        if digest and _HASH_RE.match(digest):
            ref = ArtifactRef(
                kind="observation",
                sha256=digest,
                size_bytes=0,
                uri=f"artifact://{digest}",
                source_uri=obs.data_uri,
            )
            reg.register_artifact(ref)
            rec = TransformationRecord(
                transformation_id=f"xform-obs-{obs.id}",
                pipeline_step="ingestion",
                algorithm="capture",
                model_version="v1",
                source_artifact_refs=(),
                derived_artifact_ref=ref,
                timestamp=obs.timestamp if obs.timestamp else 0.0,
                processing_metadata={"sensor_type": obs.sensor_type, "frame_id": obs.frame_id},
                confidence_provenance="none",
            )
            reg.record_transformation(rec)

    meta = getattr(world, "metadata", None) or {}
    runs = meta.get("ensemble_runs") or {}
    if not isinstance(runs, dict):
        runs = {}
    for _, run in sorted(runs.items()):
        for m in run.get("members", []):
            digest = m.get("output_sha256") or ""
            if digest and _HASH_RE.match(digest):
                ref = ArtifactRef(
                    kind="fused_output",
                    sha256=digest,
                    size_bytes=0,
                    uri=f"artifact://{digest}",
                )
                reg.register_artifact(ref)
                rec = TransformationRecord(
                    transformation_id=f"xform-ensemble-{run.get('task', '')}-{m.get('model', '')}",
                    pipeline_step="reconstruction",
                    algorithm=m.get("model", "ensemble"),
                    model_version=m.get("revision", "v1"),
                    source_artifact_refs=(),
                    derived_artifact_ref=ref,
                    timestamp=0.0,
                    processing_metadata={
                        "task": run.get("task"),
                        "provenance": m.get("provenance"),
                    },
                    confidence_provenance="none",
                )
                reg.record_transformation(rec)
        fused = run.get("fused")
        if fused:
            digest = fused.get("output_sha256") or ""
            if digest and _DIGEST_RE.match(digest):
                ref = ArtifactRef(
                    kind="fused_output",
                    sha256=digest,
                    size_bytes=0,
                    uri=f"artifact://{digest}",
                )
                reg.register_artifact(ref)
                rec = TransformationRecord(
                    transformation_id=f"xform-ensemble-fused-{run.get('task', '')}",
                    pipeline_step="reconstruction",
                    algorithm="ensemble_fusion",
                    model_version=fused.get("method", "v1"),
                    source_artifact_refs=(),
                    derived_artifact_ref=ref,
                    timestamp=0.0,
                    processing_metadata={
                        "method": fused.get("method"),
                        "provenance": fused.get("provenance"),
                    },
                    confidence_provenance="none",
                )
                reg.record_transformation(rec)
    return reg


def verify_artifact_integrity(store: Any, registry: ProvenanceArtifactRegistry) -> List[dict]:
    """Tamper detection: every artifact node's sha256 must match the store's bytes.

    Returns one entry per failed artifact; an empty list means every registered
    artifact still hashes to its recorded digest. An artifact missing from the
    store or whose bytes no longer hash to its digest is reported -- an edited
    artifact is detectable, never silently trusted.
    """
    failures: List[dict] = []
    for ref in registry.all_artifacts():
        try:
            data = store.get(ref.uri)
        except Exception:
            failures.append(
                {
                    "artifact": ref.sha256,
                    "kind": ref.kind,
                    "uri": ref.uri,
                    "reason": "artifact missing from store",
                }
            )
            continue
        actual = hashlib.sha256(data).hexdigest()
        if actual != ref.sha256:
            failures.append(
                {
                    "artifact": ref.sha256,
                    "kind": ref.kind,
                    "uri": ref.uri,
                    "reason": "hash mismatch",
                    "recorded": ref.sha256,
                    "actual": actual,
                }
            )
    return failures


# ------------------------------------------------------------------ ProvenanceGraph extensions

