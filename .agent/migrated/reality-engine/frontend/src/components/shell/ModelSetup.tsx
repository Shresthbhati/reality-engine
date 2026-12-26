"use client";

import { useEffect, useState } from "react";
import { apiGet, apiPost } from "@/lib/api/client";

interface ModelStatus {
  dev_mode: boolean;
  benchmark: { gpu_name: string; vram_mb: number; ram_mb: number } | null;
  models: { name: string; allowed: boolean; reason: string; downloaded: boolean; pending: boolean; size_mb: number | null }[];
  pending_mb: number;
  download: { running: boolean; current: string | null; results: { model: string; status: string; note: string }[] };
}

const size = (mb: number) => (mb >= 1000 ? `${(mb / 1000).toFixed(1)} GB` : `${mb} MB`);

/** First-run card: what the benchmark allows on this PC, and a confirmed download of exactly that. */
export default function ModelSetup() {
  const [status, setStatus] = useState<ModelStatus | null>(null);
  const [hidden, setHidden] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const running = status?.download.running ?? false;

  useEffect(() => {
    let cancelled = false;
    const load = () => apiGet<ModelStatus>("/api/engines/models").then((s) => !cancelled && setStatus(s), () => {});
    load();
    const timer = running ? setInterval(load, 3000) : null;
    return () => {
      cancelled = true;
      if (timer) clearInterval(timer);
    };
  }, [running]);

  if (!status || hidden) return null;
  const { benchmark, download, models } = status;
  const failed = download.results.filter((r) => r.status === "failed");
  if (benchmark && !running && status.pending_mb === 0 && failed.length === 0) return null;

  const act = async (path: string, body?: unknown) => {
    setError(null);
    try {
      await apiPost(path, body);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
    await apiGet<ModelStatus>("/api/engines/models").then(setStatus, () => {});
  };
  const pending = models.filter((m) => m.pending);
  const blocked = models.filter((m) => !m.allowed);

  return (
    <section
      aria-label="Model setup"
      className="fixed bottom-16 right-4 z-40 w-[min(24rem,calc(100vw-2rem))] max-h-[70vh] overflow-auto rounded-lg border p-4 text-sm shadow-lg"
      style={{ background: "var(--bg-base)" }}
    >
      <h2 className="font-semibold">Models for this PC{status.dev_mode ? " (developer mode: all allowed)" : ""}</h2>
      {benchmark ? (
        <p className="mt-1">
          {benchmark.gpu_name || "No usable GPU"} · {size(benchmark.vram_mb)} VRAM · {size(benchmark.ram_mb)} RAM
        </p>
      ) : (
        <p className="mt-1">This PC has not been measured yet, so nothing is offered for download.</p>
      )}
      {pending.length > 0 && !running && (
        <details className="mt-2">
          <summary>{pending.length} to download</summary>
          <ul>
            {pending.map((m) => (
              <li key={m.name}>{m.name} · {size(m.size_mb ?? 0)}</li>
            ))}
          </ul>
        </details>
      )}
      {blocked.length > 0 && (
        <details className="mt-1">
          <summary>{blocked.length} not allowed on this PC</summary>
          <ul>
            {blocked.map((m) => (
              <li key={m.name}>{m.name}: {m.reason}</li>
            ))}
          </ul>
        </details>
      )}
      <p role="status" className="mt-2">
        {running ? `Downloading ${download.current ?? ""} (${download.results.length} done)` : ""}
      </p>
      {failed.map((r) => (
        <p key={r.model}>{r.model} failed: {r.note}</p>
      ))}
      {error && <p role="alert">{error}</p>}
      <div className="mt-3 flex gap-2">
        {!benchmark && (
          <button type="button" className="rounded border px-3 py-1" onClick={() => act("/api/engines/models/benchmark")}>
            Measure this PC
          </button>
        )}
        {benchmark && !running && pending.length > 0 && (
          <button type="button" className="rounded border px-3 py-1 font-semibold"
            onClick={() => act("/api/engines/models/download", { confirm_mb: status.pending_mb })}>
            Download {size(status.pending_mb)}
          </button>
        )}
        <button type="button" className="rounded border px-3 py-1" onClick={() => setHidden(true)}>
          {running ? "Hide" : "Not now"}
        </button>
      </div>
    </section>
  );
}
