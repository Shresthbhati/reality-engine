"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import PageHeader from "@/components/ui/PageHeader";
import StateBlock from "@/components/ui/StateBlock";
import { isApiError, listWorlds } from "@/lib/api";
import { apiGet, apiPost } from "@/lib/api/client";
import { downloadArtifact } from "@/lib/api/download";
import { useApi } from "@/lib/api/hooks";
import { mergeDeliveries, type ExportItem, type ShareItem } from "@/lib/deliveries/deliveries-model";

const say = (e: unknown) => (isApiError(e) ? e.describe() : e instanceof Error ? e.message : String(e));

// ponytail: two calls per world, all at once; one server-side list is the fix when worlds reach the hundreds.
async function load() {
  const { rows: worlds } = await listWorlds();
  const exports: ExportItem[] = [];
  const links: ShareItem[] = [];
  const failed: string[] = [];
  await Promise.all(
    worlds.flatMap((w) => {
      const base = `/api/worlds/${encodeURIComponent(w.id)}`;
      const at = { worldId: w.id, worldName: w.name };
      return [
        apiGet<{ artifacts: ExportItem[] }>(`${base}/derived-artifacts`).then(
          (r) => void exports.push(...r.artifacts.map((a) => ({ ...a, ...at }))),
          () => void failed.push(`exports of ${w.name}`),
        ),
        apiGet<{ items: ShareItem[] }>(`${base}/shares`).then(
          (r) => void links.push(...r.items.map((l) => ({ ...l, ...at }))),
          () => void failed.push(`share links of ${w.name}`),
        ),
      ];
    }),
  );
  return { rows: mergeDeliveries(exports, [], links), failed };
}

const date = (iso: string | null) => (iso ? new Date(iso).toLocaleDateString() : "Not recorded");

export default function DeliveriesPage() {
  const { data, error, refetch } = useApi(load, []);
  const [revokeError, setRevokeError] = useState<string | null>(null);
  const [downloadError, setDownloadError] = useState<string | null>(null);
  const [report, setReport] = useState<string | null>(null);
  // an old /reports/:id link arrives as ?report=
  useEffect(() => {
    void Promise.resolve().then(() => setReport(new URLSearchParams(window.location.search).get("report")));
  }, []);

  const revoke = async (worldId: string, shareId: string) => {
    if (!window.confirm("Revoke this share link? Anyone who has it loses access.")) return;
    setRevokeError(null);
    try {
      await apiPost(`/api/worlds/${encodeURIComponent(worldId)}/shares/${encodeURIComponent(shareId)}/revoke`);
      refetch();
    } catch (e) {
      setRevokeError(say(e));
    }
  };

  const download = async (url: string, filename: string) => {
    setDownloadError(null);
    try {
      await downloadArtifact(url, filename);
    } catch (e) {
      setDownloadError(say(e));
    }
  };

  return (
    <div className="flex h-full flex-col">
      <PageHeader title="Deliveries" />
      <div className="flex-1 space-y-3 overflow-auto p-6 text-xs">
        {report && <StateBlock kind="partial" title={`Report ${report} cannot be shown`} reason="The API does not list or serve reports." />}
        {revokeError && <StateBlock kind="error" title="The link was not revoked" reason={revokeError} />}
        {downloadError && <StateBlock kind="error" title="The file was not downloaded" reason={downloadError} />}
        {error ? (
          <StateBlock kind="error" title="Could not load deliveries" reason={say(error)} action={{ label: "Retry", onClick: refetch }} />
        ) : !data ? (
          <StateBlock kind="loading" title="Loading deliveries" />
        ) : (
          <>
            {data.failed.length > 0 && (
              <StateBlock kind="partial" title="Some deliveries are missing" reason={`Not loaded: ${data.failed.join(", ")}`} action={{ label: "Retry", onClick: refetch }} />
            )}
            {data.rows.length === 0 ? (
              data.failed.length === 0 && <StateBlock kind="empty" title="No deliveries yet" reason="Exports and share links of your worlds appear here." />
            ) : (
              <table className="w-full text-left">
                <thead className="text-[var(--text-tertiary)]">
                  <tr>{["Name", "Type", "World", "Version", "Created", "Status", "Action"].map((h) => <th key={h} scope="col" className="py-1 pr-3 font-medium">{h}</th>)}</tr>
                </thead>
                <tbody>
                  {data.rows.map((r) => (
                    <tr key={r.key} className="border-t border-[var(--border)]">
                      <td className="py-2 pr-3">{r.name}</td>
                      <td className="pr-3">{r.type}</td>
                      <td className="pr-3">{r.worldName}</td>
                      <td className="pr-3 font-mono">{r.version}</td>
                      <td className="pr-3">{date(r.created)}</td>
                      <td className="pr-3">{r.status}</td>
                      <td className="space-x-2 whitespace-nowrap">
                        <Link href={`/worlds/${encodeURIComponent(r.worldId)}`} className="text-[var(--accent)] underline">Open world</Link>
                        {r.download && (
                          <button type="button" onClick={() => download(r.download!.url, r.download!.filename)} className="cursor-pointer text-[var(--accent)] underline">Download</button>
                        )}
                        {r.link && (
                          <>
                            <span className="text-[var(--text-secondary)]">Read-only · {r.link.expires ? `expires ${date(r.link.expires)}` : "no expiry"}</span>
                            {r.link.active && (
                              <button type="button" onClick={() => revoke(r.worldId, r.link!.id)} className="cursor-pointer text-[var(--error)] underline">Revoke</button>
                            )}
                          </>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </>
        )}
      </div>
    </div>
  );
}
