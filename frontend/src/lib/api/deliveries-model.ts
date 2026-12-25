/**
 * Deliveries view model (UI08): one table — name, type, world and version, created,
 * status, action. Pure transformation of delivery rows into table rows; no fetching
 * here so it stays unit-testable (tests/contract/deliveries-model.test.mts).
 */

export type DeliveryType =
  | "Plan PDF"
  | "DXF"
  | "IFC"
  | "GLB"
  | "Schedule"
  | "Report"
  | "Share link";

export type DeliveryStatus = "pending" | "ready" | "failed";

export interface DeliveryRow {
  id: string;
  name: string;
  type: DeliveryType;
  worldId: string;
  worldName: string;
  versionId: string;
  version: string | null;
  createdAt: string;
  status: DeliveryStatus;
  scope: string | null;
  expiresAt: string | null;
}

export interface DeliveryViewRow {
  id: string;
  name: string;
  type: string;
  world: string;
  version: string | null;
  created: string;
  status: string;
  statusKind: "ready" | "pending" | "failed";
  action: string;
  scope: string | null;
  expires: string | null;
}

export function statusLabel(status: DeliveryStatus): string {
  switch (status) {
    case "ready":
      return "Ready";
    case "failed":
      return "Failed";
    default:
      return "Pending";
  }
}

export function typeLabel(type: DeliveryType): string {
  return type;
}

export function relativeTime(iso: string | null | undefined, now: number): string | null {
  if (!iso) return null;
  const t = Date.parse(/(Z|[+-]\d\d:?\d\d)$/i.test(iso) ? iso : `${iso}Z`);
  if (Number.isNaN(t)) return null;
  const sec = Math.max(0, Math.round((now - t) / 1000));
  if (sec < 60) return "Just now";
  const min = Math.round(sec / 60);
  if (min < 60) return `${min} min ago`;
  const hr = Math.round(min / 60);
  if (hr < 24) return `${hr} h ago`;
  const day = Math.round(hr / 24);
  return day === 1 ? "Yesterday" : `${day} days ago`;
}

/** Turn API delivery rows into table rows, newest first. Share links get "Revoke";
 *  everything else gets "Download" when ready, otherwise nothing actionable. */
export function deliveryViewModel(rows: DeliveryRow[], now: number): DeliveryViewRow[] {
  return [...rows]
    .sort((a, b) => Date.parse(b.createdAt) - Date.parse(a.createdAt))
    .map((r) => {
      const ready = r.status === "ready";
      const action = r.type === "Share link" ? "Revoke" : ready ? "Download" : "—";
      return {
        id: r.id,
        name: r.name,
        type: typeLabel(r.type),
        world: r.worldName,
        version: r.version,
        created: relativeTime(r.createdAt, now) ?? r.createdAt,
        status: statusLabel(r.status),
        statusKind: r.status,
        action,
        scope: r.scope,
        expires: r.expiresAt ? `Expires ${relativeTime(r.expiresAt, now) ?? r.expiresAt}` : null,
      };
    });
}
