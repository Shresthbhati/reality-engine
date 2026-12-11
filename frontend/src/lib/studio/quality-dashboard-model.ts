/**
 * Pure model for the Reconstruction Quality & Uncertainty Dashboard (Program 5).
 *
 * Separates Camera, Geometry, Spatial, and Processing quality without inventing
 * or averaging unrelated metrics into a misleading overall score.
 */
import type { WorldStatus } from "@/lib/api/reconstructions";
import type { JobStage } from "@/lib/api/job-stages";
import type { CamerasPayload, WorldIR } from "@/types/worldir";
import type { MeshLike } from "@/lib/viewport/geometry-integrity";
import { analyzeMeshTopology } from "../viewport/mesh-diagnostics.ts";

export type MetricProvenance = "measured" | "estimated" | "model_predicted" | "unverified" | "not_available";

export interface QualityMetricRow {
  id: string;
  label: string;
  value: string;
  provenance: MetricProvenance;
  detail?: string;
}

export interface ConfidenceBreakdown {
  measured: number;
  reconstructed: number;
  estimated: number;
  unknown: number;
  lowConfidenceCount: number;
}

export interface ReconstructionQualityReport {
  camera: QualityMetricRow[];
  geometry: QualityMetricRow[];
  spatial: QualityMetricRow[];
  processing: QualityMetricRow[];
  confidence: ConfidenceBreakdown;
}

export interface QualityReportInput {
  status: WorldStatus | null | undefined;
  world: WorldIR | null | undefined;
  points: Float32Array | null | undefined;
  mesh: MeshLike | null | undefined;
  cameras: CamerasPayload | null | undefined;
  stages?: JobStage[] | null;
}

function fmtInt(n: number | null | undefined): string {
  return typeof n === "number" && Number.isFinite(n) ? n.toLocaleString() : "Not available";
}

export function buildReconstructionQualityReport(input: QualityReportInput): ReconstructionQualityReport {
  const { status, world, points, mesh, cameras, stages } = input;
  const model = status?.model ?? null;
  const reconMeta = world?.metadata?.reconstruction;
  const depthMeta = world?.metadata?.depth;
  const scaleMeta = world?.metadata?.scale;

  // 1. Camera quality
  const totalImages = model?.images_used ?? reconMeta?.cameras_input ?? status?.evidence?.length ?? null;
  const registeredImages =
    model?.images_registered ?? reconMeta?.cameras_registered ?? cameras?.cameras?.length ?? null;
  const unregisteredImages =
    typeof totalImages === "number" && typeof registeredImages === "number"
      ? Math.max(0, totalImages - registeredImages)
      : null;
  const regRatio =
    typeof totalImages === "number" && totalImages > 0 && typeof registeredImages === "number"
      ? `${((registeredImages / totalImages) * 100).toFixed(1)}%`
      : "Not available";

  const camera: QualityMetricRow[] = [
    {
      id: "cam-total",
      label: "Total images",
      value: fmtInt(totalImages),
      provenance: totalImages !== null ? "measured" : "not_available",
    },
    {
      id: "cam-registered",
      label: "Registered images",
      value: fmtInt(registeredImages),
      provenance: registeredImages !== null ? "measured" : "not_available",
    },
    {
      id: "cam-unregistered",
      label: "Unregistered / waiting",
      value: fmtInt(unregisteredImages),
      provenance: unregisteredImages !== null ? "measured" : "not_available",
    },
    {
      id: "cam-ratio",
      label: "Registration ratio",
      value: regRatio,
      provenance: regRatio !== "Not available" ? "measured" : "not_available",
    },
    {
      id: "cam-reproj",
      label: "Reprojection error",
      value: "Not recorded",
      provenance: "not_available",
      detail: "Backend WorldIR/WorldStatus does not expose mean reprojection px",
    },
    {
      id: "cam-outliers",
      label: "Registration status",
      value: reconMeta?.registration_status ?? (model?.outcome ?? "Not available"),
      provenance: reconMeta?.registration_status || model?.outcome ? "measured" : "not_available",
    },
  ];

  // 2. Geometry quality
  const sparsePoints = reconMeta?.points ?? (points?.length ? Math.floor(points.length / 3) : null);
  const densePoints = depthMeta?.dense_points ?? null;
  let meshVertices = mesh?.positions?.length ? Math.floor(mesh.positions.length / 3) : 0;
  let meshTriangles = mesh?.indices?.length ? Math.floor(mesh.indices.length / 3) : 0;
  if (world?.geometries) {
    for (const g of Object.values(world.geometries)) {
      if (typeof g.vertex_count === "number" && g.vertex_count > meshVertices) meshVertices = g.vertex_count;
      if (typeof g.triangle_count === "number" && g.triangle_count > meshTriangles) meshTriangles = g.triangle_count;
    }
  }
  const scaleState = scaleMeta?.state ?? model?.scale?.state ?? null;
  const meshTopo = analyzeMeshTopology(mesh);

  const geometry: QualityMetricRow[] = [
    {
      id: "geom-sparse",
      label: "Sparse point count",
      value: sparsePoints !== null ? fmtInt(sparsePoints) : "Not available",
      provenance: sparsePoints !== null ? "measured" : "not_available",
    },
    {
      id: "geom-dense",
      label: "Dense point count",
      value: densePoints !== null ? fmtInt(densePoints) : "Not available",
      provenance: densePoints !== null ? "model_predicted" : "not_available",
    },
    {
      id: "geom-mesh-verts",
      label: "Mesh vertex count",
      value: meshVertices > 0 ? fmtInt(meshVertices) : "Not available",
      provenance: meshVertices > 0 ? "measured" : "not_available",
    },
    {
      id: "geom-mesh-tris",
      label: "Triangle count",
      value: meshTriangles > 0 ? fmtInt(meshTriangles) : "Not available",
      provenance: meshTriangles > 0 ? "measured" : "not_available",
    },
    {
      id: "geom-scale",
      label: "Scale calibration",
      value: scaleState ?? "Not recorded",
      provenance: scaleState === "metric" ? "measured" : scaleState ? "estimated" : "not_available",
    },
    {
      id: "geom-surface",
      label: "Surface mode",
      value: model?.dense ? `${model.dense.state} (${model.dense.detail})` : "Not recorded",
      provenance: model?.dense ? "measured" : "not_available",
    },
    {
      id: "geom-boundary",
      label: "Boundary edges",
      value: meshTopo ? fmtInt(meshTopo.boundaryEdgeCount) : "Not available",
      provenance: meshTopo ? "measured" : "not_available",
    },
    {
      id: "geom-nonmanifold",
      label: "Non-manifold edges",
      value: meshTopo ? fmtInt(meshTopo.nonManifoldEdgeCount) : "Not available",
      provenance: meshTopo ? "measured" : "not_available",
    },
    {
      id: "geom-watertight",
      label: "Watertight topology",
      value: meshTopo ? (meshTopo.isWatertight ? "Yes (closed manifold)" : `No (${meshTopo.connectedComponents} component(s))`) : "Not available",
      provenance: meshTopo ? "measured" : "not_available",
    },
  ];

  // 3. Spatial quality & Confidence breakdown
  const entities = Object.values(world?.entities ?? {});
  let buildings = 0;
  let storeys = 0;
  let rooms = 0;
  let missingGeometry = 0;
  let uncertainEntities = 0;
  const confidence: ConfidenceBreakdown = {
    measured: 0,
    reconstructed: 0,
    estimated: 0,
    unknown: 0,
    lowConfidenceCount: 0,
  };

  for (const e of entities) {
    const t = String(e.type ?? "").toLowerCase();
    if (t === "building") buildings += 1;
    else if (t === "storey" || t === "level" || t === "floor_level") storeys += 1;
    else if (t === "room" || t === "space" || t === "corridor") rooms += 1;
    else if (!e.geometry_ids || e.geometry_ids.length === 0) missingGeometry += 1;

    if (typeof e.confidence === "number" && Number.isFinite(e.confidence) && e.confidence < 0.5) {
      uncertainEntities += 1;
      confidence.lowConfidenceCount += 1;
    }

    const prov = String(e.provenance ?? "UNKNOWN").toUpperCase();
    if (prov === "OBSERVED") confidence.measured += 1;
    else if (prov === "RECONSTRUCTED") confidence.reconstructed += 1;
    else if (prov === "INFERRED" || prov === "ESTIMATED") confidence.estimated += 1;
    else confidence.unknown += 1;
  }

  const spatial: QualityMetricRow[] = [
    { id: "sp-buildings", label: "Buildings", value: fmtInt(buildings), provenance: world ? "measured" : "not_available" },
    { id: "sp-storeys", label: "Storeys", value: fmtInt(storeys), provenance: world ? "measured" : "not_available" },
    { id: "sp-rooms", label: "Rooms / spaces", value: fmtInt(rooms), provenance: world ? "measured" : "not_available" },
    { id: "sp-total", label: "Total entities", value: fmtInt(entities.length), provenance: world ? "measured" : "not_available" },
    {
      id: "sp-nogeom",
      label: "Entities missing geometry",
      value: fmtInt(missingGeometry),
      provenance: world ? "measured" : "not_available",
    },
    {
      id: "sp-uncertain",
      label: "Low-confidence entities (<50%)",
      value: fmtInt(uncertainEntities),
      provenance: world ? "measured" : "not_available",
    },
  ];

  // 4. Processing quality
  const totalStageSec =
    stages && stages.length > 0
      ? stages.reduce((acc, s) => acc + (typeof s.durationS === "number" ? s.durationS : 0), 0)
      : null;
  const failedStages = stages ? stages.filter((s) => s.status === "failed").length : null;
  const availableArtifacts = [
    world ? "WorldIR" : null,
    points ? "PointCloud" : null,
    mesh ? "Mesh" : null,
    cameras?.cameras?.length ? "Cameras" : null,
  ].filter(Boolean);

  const processing: QualityMetricRow[] = [
    {
      id: "proc-state",
      label: "Job state",
      value: status?.state_label ?? status?.job?.status ?? "Not available",
      provenance: status ? "measured" : "not_available",
    },
    {
      id: "proc-time",
      label: "Recorded stage duration",
      value: totalStageSec !== null ? `${totalStageSec.toFixed(1)}s` : "Not available",
      provenance: totalStageSec !== null ? "measured" : "not_available",
    },
    {
      id: "proc-failures",
      label: "Stage failures",
      value: failedStages !== null ? fmtInt(failedStages) : "Not available",
      provenance: failedStages !== null ? "measured" : "not_available",
    },
    {
      id: "proc-artifacts",
      label: "Loaded artifacts",
      value: availableArtifacts.length > 0 ? availableArtifacts.join(", ") : "None loaded",
      provenance: "measured",
    },
  ];

  return { camera, geometry, spatial, processing, confidence };
}
