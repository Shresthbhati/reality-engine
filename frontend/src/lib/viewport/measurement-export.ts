/**
 * Measurement Export helpers (Workstream H).
 *
 * Exports saved measurements as CSV or JSON while strictly preserving
 * units, scale calibration state, uncertainty, and measurement provenance.
 */
import { unitLabelFromRow } from "./measure-model.ts";

export interface ExportableMeasurement {
  id: string;
  kind: string;
  label?: string | null;
  value: number;
  verified_value?: number | null;
  unit: string;
  uncertainty?: number | null;
  state?: string | null;
  method?: string | null;
  coordinate_frame?: string | null;
}

export function formatMeasurementsJson(
  measurements: readonly ExportableMeasurement[],
  context: { worldId: string; scaleState: string; coordinateFrame: string | null },
): string {
  return JSON.stringify(
    {
      world_id: context.worldId,
      scale_state: context.scaleState,
      coordinate_frame: context.coordinateFrame ?? "not_recorded",
      count: measurements.length,
      measurements: measurements.map((m) => ({
        id: m.id,
        kind: m.kind,
        label: m.label ?? null,
        value: m.value,
        verified_value: m.verified_value ?? null,
        unit: unitLabelFromRow(m.unit),
        raw_unit: m.unit,
        uncertainty: m.uncertainty ?? null,
        state: m.state ?? "not_recorded",
        method: m.method ?? "not_recorded",
      })),
    },
    null,
    2,
  );
}

function csvCell(v: unknown): string {
  const s = v === null || v === undefined ? "" : String(v);
  if (s.includes(",") || s.includes('"') || s.includes("\n")) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

export function formatMeasurementsCsv(measurements: readonly ExportableMeasurement[]): string {
  const header = ["id", "kind", "label", "value", "verified_value", "unit", "uncertainty", "state", "method"];
  const rows = measurements.map((m) =>
    [
      m.id,
      m.kind,
      m.label ?? "",
      m.value,
      m.verified_value ?? "",
      unitLabelFromRow(m.unit),
      m.uncertainty ?? "",
      m.state ?? "not_recorded",
      m.method ?? "not_recorded",
    ]
      .map(csvCell)
      .join(","),
  );
  return [header.join(","), ...rows].join("\n");
}
