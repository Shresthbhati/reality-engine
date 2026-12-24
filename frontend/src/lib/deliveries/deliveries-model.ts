/** Deliveries (36_UI_SPEC §6): everything that left a world, one list. A version is shown only when recorded. */

interface InWorld {
  worldId: string;
  worldName: string;
}
/** GET /api/worlds/{id}/derived-artifacts: download_url is null when no file is stored */
export interface ExportItem extends InWorld {
  artifact_id: string;
  kind: string;
  built_from_version_id: string | null;
  stale: boolean;
  created_at: string | null;
  download_url: string | null;
}
/** the API has no report list today; the shape the merge accepts when it does */
export interface ReportItem extends InWorld {
  id: string;
  title: string;
  created_at: string | null;
  version_id: string | null;
}
/** GET /api/worlds/{id}/shares */
export interface ShareItem extends InWorld {
  id: string;
  label: string | null;
  share_url: string;
  created_at: string | null;
  expires_at: string | null;
  revoked_at: string | null;
  is_active: boolean;
}

export interface Delivery extends InWorld {
  key: string;
  name: string;
  type: string;
  version: string;
  created: string | null;
  status: string;
  /** exports with a stored file */
  download?: { url: string; filename: string };
  /** share links only */
  link?: { id: string; url: string; expires: string | null; active: boolean };
}

const UNKNOWN = "Version unknown";
// the same endings ExportPanel saves under; any format not listed is its own
const ENDINGS: Record<string, string> = { blender: "py", godot: "json", cityjson: "json", citygml: "gml", package_zip: "zip", room_schedule_csv: "csv", floorplan_svg: "svg", floorplan_dxf: "dxf", room_report_pdf: "pdf", floorplan_pdf: "pdf", multisheet_floorplan_pdf: "pdf" };
const TYPES: Record<string, string> = {
  floorplan_pdf: "Plan PDF",
  multisheet_floorplan_pdf: "Plan PDF",
  floorplan_dxf: "DXF",
  floorplan_svg: "Plan SVG",
  room_report_pdf: "Report",
  room_schedule_csv: "Schedule",
  package_zip: "World package",
};

export function mergeDeliveries(exports: ExportItem[], reports: ReportItem[], links: ShareItem[]): Delivery[] {
  const rows: Delivery[] = [
    ...exports.map((e) => {
      const format = e.kind.replace(/^export:/, "");
      const type = TYPES[format] ?? format.toUpperCase();
      return {
        key: `export-${e.artifact_id}`, name: `${e.worldName} · ${type}`, type, worldId: e.worldId, worldName: e.worldName,
        version: e.built_from_version_id || UNKNOWN, created: e.created_at,
        ...(e.download_url ? { download: { url: e.download_url, filename: `${e.worldName}.${ENDINGS[format] ?? format}` } } : {}),
        status: !e.built_from_version_id ? UNKNOWN : e.stale ? "Older version" : "Current",
      };
    }),
    ...reports.map((r) => ({
      key: `report-${r.id}`, name: r.title, type: "Report", worldId: r.worldId, worldName: r.worldName,
      version: r.version_id || UNKNOWN, created: r.created_at, status: "Created",
    })),
    ...links.map((l) => ({
      key: `link-${l.id}`, name: l.label || "Read-only link", type: "Share link", worldId: l.worldId, worldName: l.worldName,
      version: UNKNOWN, created: l.created_at,
      status: l.revoked_at ? "Revoked" : l.is_active ? "Active" : "Expired",
      link: { id: l.id, url: l.share_url, expires: l.expires_at, active: l.is_active },
    })),
  ];
  // stable: undated rows keep the server's newest-first order, after the dated ones
  return rows.sort((a, b) => (Date.parse(b.created ?? "") || 0) - (Date.parse(a.created ?? "") || 0));
}
