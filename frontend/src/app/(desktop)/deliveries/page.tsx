"use client";

import { StateBlock } from "@/components/ui/StateBlock";
import { deliveryViewModel, type DeliveryViewRow } from "@/lib/api/deliveries-model";

/**
 * Deliveries (UI08): one table — name, type, world and version, created, status, action.
 * Share links show scope, expiry and a Revoke button. No backend list-deliveries
 * endpoint exists yet, so the page renders empty until one is wired; failures and
 * loading use StateBlock (UI07) rather than an empty list or a fabricated zero.
 */
export interface DeliveriesPageProps {
  rows: DeliveryViewRow[];
  loading: boolean;
  error: string | null;
}

export default function DeliveriesPage({ rows, loading, error }: DeliveriesPageProps) {
  if (error) {
    return <StateBlock kind="error" title="Deliveries" reason={error} action={{ label: "Retry", onClick: () => {} }} />;
  }
  if (loading) return <StateBlock kind="loading" title="Loading deliveries…" />;
  if (rows.length === 0) {
    return (
      <StateBlock
        kind="empty"
        title="No deliveries yet."
        reason="Exports appear here once a world has been exported to a plan, model or report."
        action={{ label: "New capture", onClick: () => {} }}
      />
    );
  }
  return (
    <div className="overflow-x-auto border border-line rounded-lg bg-surface">
      <table className="w-full text-left text-sm border-collapse">
        <thead>
          <tr className="border-b border-line bg-elevated">
            <th className="p-3 text-fg font-semibold">Name</th>
            <th className="p-3 text-fg font-semibold">Type</th>
            <th className="p-3 text-fg font-semibold">World</th>
            <th className="p-3 text-fg font-semibold">Version</th>
            <th className="p-3 text-fg font-semibold">Created</th>
            <th className="p-3 text-fg font-semibold">Status</th>
            <th className="p-3 text-fg font-semibold">Action</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.id} className="border-b border-line-subtle hover:bg-hover">
              <td className="p-3 text-fg">{r.name}</td>
              <td className="p-3 text-fg-muted">{r.type}</td>
              <td className="p-3 text-fg-muted">{r.world}</td>
              <td className="p-3 text-fg-muted">{r.version ?? "—"}</td>
              <td className="p-3 text-fg-muted">{r.created}</td>
              <td className="p-3">{r.statusKind === "failed" ? "Failed" : r.statusKind === "ready" ? "Ready" : "Pending"}</td>
              <td className="p-3">{r.action}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
