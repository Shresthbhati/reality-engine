import { apiGet, apiPost } from "./client";

export type ExportFormat =
  | "gltf"
  | "glb"
  | "usda"
  | "obj"
  | "ply"
  | "stl"
  | "dae"
  | "ifc"
  | "blender"
  | "cityjson"
  | "citygml"
  | "geojson"
  | "godot"
  | "floorplan_svg"
  | "floorplan_dxf"
  | "room_report_pdf"
  | "room_schedule_csv"
  | "floorplan_pdf"
  | "multisheet_floorplan_pdf";

import type { EvidenceSummary, ExportElement } from "@/lib/export/evidence-model";

export interface ExportResult {
  version_id: string;
  format: ExportFormat;
  artifact_uri: string;
  download_url: string;
  content_hash: string;
  entities_exported: string[];
  entities_skipped: string[];
  skip_reasons: string[];
  /** per exported element: measured vs inferred and confidence (T-2.7) */
  elements: ExportElement[];
  evidence_summary: EvidenceSummary;
  /** model units vs metres, and on what evidence (shared by the legacy and evidence-world exports) */
  scale?: {
    state: string;
    units: "m" | "model_units";
    metric_export_ready: boolean;
    calibration_status: string | null;
    basis: string | null;
    warnings: string[];
  };
}

/** Exports the world's current (or ?version=) WorldIR to a real format
 * via sdk.reality.export() -- POST /api/worlds/{id}/export. */
export function exportWorld(
  worldId: string,
  format: ExportFormat,
  version?: string,
): Promise<ExportResult> {
  // 60s, not the client's 15s default: building a gltf/godot bundle for a big world can exceed it
  return apiPost<ExportResult>(
    `/api/worlds/${encodeURIComponent(worldId)}/export`,
    { format, version: version ?? null },
    { timeoutMs: 60_000 },
  );
}

export interface ExportFormatStatus {
  format: string;
  available: boolean;
  reason: string | null;
}

/** Which formats this world can export right now, with a one-line reason when not. */
export async function listExportFormats(worldId: string): Promise<ExportFormatStatus[]> {
  const res = await apiGet<{ formats: ExportFormatStatus[] }>(
    `/api/worlds/${encodeURIComponent(worldId)}/export/formats`,
  );
  return res.formats;
}

export interface DerivedArtifactDto {
  artifact_id: string;
  kind: string;
  built_from_version_id: string | null;
  stale: boolean;
}

export interface DerivedArtifactsResponse {
  world_id: string;
  current_version_id: string | null;
  artifacts: DerivedArtifactDto[];
  stale_count: number;
}

/** List recorded exports for this world and whether any predate HEAD. */
export async function listDerivedArtifacts(worldId: string): Promise<DerivedArtifactsResponse> {
  return apiGet<DerivedArtifactsResponse>(
    `/api/worlds/${encodeURIComponent(worldId)}/derived-artifacts`,
  );
}
