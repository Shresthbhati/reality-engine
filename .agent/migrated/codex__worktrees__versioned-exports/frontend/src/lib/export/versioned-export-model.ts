/**
 * Pure frontend model for version-specific Reality Studio exports (RELEASE.md 1.0).
 *
 * Keeps version selection, filename provenance, scale honesty, and response
 * verification testable without React or a running browser.
 */
import type { ExportFormat, ExportResult } from "../api/export.ts";

/** Core 1.0 release export formats declared in RELEASE.md. */
export const RELEASE_EXPORT_FORMATS: ReadonlySet<ExportFormat> = new Set<ExportFormat>([
  "floorplan_pdf",
  "floorplan_dxf",
  "ifc",
  "glb",
]);

export interface ExportVersionOption {
  id: string;
  label: string;
  isCurrent?: boolean;
  createdAt?: string | null;
}

/** Resolve which version ID to export; never invents a version when lineage is empty. */
export function resolveExportVersionId(
  selectedVersionId: string | null | undefined,
  currentVersionId: string | null | undefined,
  versions: readonly ExportVersionOption[] = [],
): string | null {
  if (selectedVersionId && selectedVersionId.trim()) return selectedVersionId.trim();
  if (currentVersionId && currentVersionId.trim()) return currentVersionId.trim();
  const first = versions.find((v) => v.id && v.id.trim());
  return first ? first.id.trim() : null;
}

/** Short safe filename segment for a version ID so downloads identify their revision. */
export function exportFilename(
  worldId: string,
  versionId: string | null | undefined,
  ext: string,
): string {
  const safeWorld = worldId.replace(/[^a-zA-Z0-9._-]+/g, "_") || "world";
  const safeExt = ext.replace(/^\./, "").replace(/[^a-zA-Z0-9]+/g, "") || "bin";
  if (!versionId || !versionId.trim()) {
    return `${safeWorld}.${safeExt}`;
  }
  const shortVer = versionId.trim().replace(/[^a-zA-Z0-9._-]+/g, "_").slice(0, 16);
  return `${safeWorld}-${shortVer}.${safeExt}`;
}

/** Verify the backend exported the exact version requested by the user. */
export function verifyExportedVersionMatch(
  requestedVersionId: string | null | undefined,
  returnedVersionId: string | null | undefined,
): boolean {
  if (!requestedVersionId || !requestedVersionId.trim()) {
    return Boolean(returnedVersionId && returnedVersionId.trim());
  }
  return returnedVersionId === requestedVersionId;
}

/** Honest display label for a version option in the ExportPanel selector. */
export function formatVersionOptionLabel(option: ExportVersionOption): string {
  const base = option.label?.trim() || option.id;
  return option.isCurrent ? `${base} (current)` : base;
}

/** Build the honest scale summary from a backend ExportResult.scale block. */
export function describeExportScale(
  scale: ExportResult["scale"],
): { metric: boolean; text: string } | null {
  if (!scale) return null;
  if (scale.metric_export_ready) {
    const basis = scale.basis ? ` from ${scale.basis}` : "";
    const cal = scale.calibration_status ? `, ${scale.calibration_status}` : "";
    return {
      metric: true,
      text: `Metric scale (metres)${basis}${cal}.`,
    };
  }
  return {
    metric: false,
    text: scale.warnings?.[0] ?? "Geometry is in model units, not metres.",
  };
}

/** Build the relative path for checking format availability of a specific version. */
export function exportFormatsPath(worldId: string, versionId?: string | null): string {
  const base = `/api/worlds/${encodeURIComponent(worldId)}/export/formats`;
  if (!versionId || !versionId.trim()) return base;
  return `${base}?version=${encodeURIComponent(versionId.trim())}`;
}
