"use client";

import React, { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import { AlertTriangle, CheckCircle2, RefreshCw, ShieldAlert, X, Cpu } from "lucide-react";
import {
  fetchReadinessSnapshot,
  isReadinessStale,
  type EndpointState,
  type ParsedAdmission,
  type ReadinessSnapshot,
} from "@/lib/api/readiness";
import { cn } from "@/lib/utils";

interface ReadinessPanelProps {
  admission?: ParsedAdmission | null;
  onClose?: () => void;
  className?: string;
}

function StatusBadge({
  tone,
  children,
}: {
  tone: "ok" | "warn" | "error" | "muted";
  children: React.ReactNode;
}) {
  const styles: Record<typeof tone, string> = {
    ok: "border-success/40 bg-success-subtle text-success",
    warn: "border-warning/40 bg-warning-subtle text-warning",
    error: "border-error/40 bg-error-subtle text-error",
    muted: "border-[var(--border)] bg-elevated text-fg-muted",
  };
  return (
    <span className={cn("inline-flex items-center rounded border px-1.5 py-0.5 text-[10px] font-medium", styles[tone])}>
      {children}
    </span>
  );
}

function EndpointIssueBanner<T>({
  label,
  state,
}: {
  label: string;
  state: EndpointState<T>;
}) {
  if (state.status === "ok") return null;
  const isDenied = state.status === "permission_denied";
  return (
    <div
      role="alert"
      data-testid={`readiness-${label.toLowerCase().replace(/\s+/g, "-")}-error`}
      className={cn(
        "rounded border px-2 py-1.5 text-[11px]",
        isDenied
          ? "border-warning/40 bg-warning-subtle text-warning"
          : "border-error/40 bg-error-subtle text-error",
      )}
    >
      <div className="flex items-center gap-1.5 font-medium">
        {isDenied ? <ShieldAlert className="h-3.5 w-3.5 shrink-0" aria-hidden /> : <AlertTriangle className="h-3.5 w-3.5 shrink-0" aria-hidden />}
        <span>
          {label}: {isDenied ? "Permission denied" : state.status === "unavailable" ? "Unavailable" : "Error"}
          {state.httpStatus ? ` (HTTP ${state.httpStatus})` : ""}
        </span>
      </div>
      {state.error && <p className="mt-0.5 text-[10px] opacity-90">{state.error}</p>}
    </div>
  );
}

export default function ReadinessPanel({ admission, onClose, className }: ReadinessPanelProps) {
  const [snapshot, setSnapshot] = useState<ReadinessSnapshot | null>(null);
  const [loading, setLoading] = useState(true);
  const [nowMs, setNowMs] = useState(() => Date.now());
  const [announcement, setAnnouncement] = useState("");

  const applySnapshot = useCallback((next: ReadinessSnapshot) => {
    setSnapshot(next);
    setNowMs(Date.now());
    setLoading(false);

    const issues: string[] = [];
    if (next.tools.status !== "ok") issues.push(`tools ${next.tools.status.replace("_", " ")}`);
    if (next.verification.status !== "ok") issues.push(`runtime ${next.verification.status.replace("_", " ")}`);
    if (next.workers.status !== "ok") issues.push(`workers ${next.workers.status.replace("_", " ")}`);
    setAnnouncement(
      issues.length > 0
        ? `Readiness updated with issues: ${issues.join(", ")}.`
        : "Machine readiness updated.",
    );
  }, []);

  const refresh = useCallback(async () => {
    setLoading(true);
    setAnnouncement("Checking machine readiness");
    const next = await fetchReadinessSnapshot();
    applySnapshot(next);
  }, [applySnapshot]);

  useEffect(() => {
    let cancelled = false;
    void fetchReadinessSnapshot().then((next) => {
      if (!cancelled) applySnapshot(next);
    });
    return () => {
      cancelled = true;
    };
  }, [applySnapshot]);

  useEffect(() => {
    const id = setInterval(() => setNowMs(Date.now()), 5000);
    return () => clearInterval(id);
  }, []);

  useEffect(() => {
    if (!onClose) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKeyDown, true); // capture: the Studio swallows Escape
    return () => window.removeEventListener("keydown", onKeyDown, true);
  }, [onClose]);

  const stale = isReadinessStale(snapshot?.fetchedAt, nowMs);
  const tools = snapshot?.tools;
  const verification = snapshot?.verification;
  const workers = snapshot?.workers;

  return (
    <section
      aria-label="Machine readiness"
      data-testid="readiness-panel"
      className={cn(
        "rounded border border-[var(--border)] bg-surface p-3 text-fg space-y-3",
        className,
      )}
    >
      <div className="sr-only" aria-live="polite">
        {announcement}
      </div>

      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border)] pb-2">
        <div className="flex items-center gap-2">
          <Cpu className="h-4 w-4 text-[var(--accent)]" aria-hidden />
          <h3 className="text-xs font-semibold uppercase tracking-wider text-fg">
            Machine Readiness
          </h3>
          {stale && (
            <span data-testid="readiness-stale">
              <StatusBadge tone="warn">Stale</StatusBadge>
            </span>
          )}
        </div>
        <div className="flex items-center gap-2">
          {snapshot?.fetchedAt && (
            <span className="text-[10px] text-fg-muted" data-testid="readiness-timestamp">
              Checked {new Date(snapshot.fetchedAt).toLocaleTimeString()}
            </span>
          )}
          <button
            type="button"
            onClick={() => void refresh()}
            disabled={loading}
            data-testid="readiness-refresh"
            className="inline-flex items-center gap-1 rounded border border-[var(--border)] bg-elevated px-2 py-0.5 text-[11px] font-medium text-fg hover:bg-surface disabled:opacity-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)]"
          >
            <RefreshCw className={cn("h-3 w-3", loading && "animate-spin")} aria-hidden />
            {loading ? "Checking…" : "Recheck"}
          </button>
          {onClose && (
            <button
              type="button"
              onClick={onClose}
              aria-label="Close readiness panel"
              data-testid="readiness-close"
              className="rounded border border-[var(--border)] p-0.5 text-fg-muted hover:bg-elevated hover:text-fg focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)]"
            >
              <X className="h-3.5 w-3.5" aria-hidden />
            </button>
          )}
        </div>
      </div>

      {/* Resource Budget (RAM / GPU VRAM / Disk) */}
      <div className="space-y-1.5" data-testid="readiness-resources">
        <h4 className="text-[11px] font-semibold uppercase tracking-wider text-fg-muted">
          Memory &amp; Storage
        </h4>
        <div className="grid grid-cols-1 gap-2 sm:grid-cols-3 text-[11px]">
          <div className="rounded border border-[var(--border)] bg-elevated px-2.5 py-2">
            <div className="font-medium text-fg">System RAM</div>
            {admission?.ram ? (
              <div className="mt-0.5 text-error" data-testid="readiness-ram-value">
                Need {admission.ram.requiredMb} MB
                {admission.ram.reserveMb !== null ? ` + ${admission.ram.reserveMb} MB reserve` : ""} ·{" "}
                {admission.ram.availableMb} MB available (from job admission)
              </div>
            ) : (
              <div className="mt-0.5 text-fg-muted" data-testid="readiness-ram-value">
                Not reported by backend
              </div>
            )}
          </div>
          <div className="rounded border border-[var(--border)] bg-elevated px-2.5 py-2">
            <div className="font-medium text-fg">GPU / VRAM</div>
            {admission?.vram ? (
              <div className="mt-0.5 text-error" data-testid="readiness-vram-value">
                Need {admission.vram.requiredMb} MB ·{" "}
                {admission.vram.freeMb !== null
                  ? `${admission.vram.freeMb} MB free`
                  : (admission.vram.detail ?? "reading unavailable")}
              </div>
            ) : (
              <div className="mt-0.5 text-fg-muted" data-testid="readiness-vram-value">
                Not reported by backend
              </div>
            )}
          </div>
          <div className="rounded border border-[var(--border)] bg-elevated px-2.5 py-2">
            <div className="font-medium text-fg">Disk space</div>
            <div className="mt-0.5 text-fg-muted" data-testid="readiness-disk-value">
              Not reported by backend
            </div>
          </div>
        </div>
      </div>

      {/* Reconstruction Tools */}
      <div className="space-y-1.5" data-testid="readiness-tools">
        <div className="flex items-center justify-between">
          <h4 className="text-[11px] font-semibold uppercase tracking-wider text-fg-muted">
            Reconstruction Tools
          </h4>
          <Link
            href="/settings"
            className="text-[10px] underline text-fg-muted hover:text-[var(--accent)] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)]"
          >
            Configure in Settings
          </Link>
        </div>
        {tools && tools.status !== "ok" && <EndpointIssueBanner label="Tools" state={tools} />}
        {tools?.status === "ok" && tools.data && (
          <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 text-[11px]">
            <div className="rounded border border-[var(--border)] bg-elevated px-2.5 py-2">
              <div className="flex items-center justify-between gap-2">
                <span className="font-medium text-fg">COLMAP</span>
                <StatusBadge tone={tools.data.colmap.found ? "ok" : "error"}>
                  {tools.data.colmap.found ? "Found" : "Not found"}
                </StatusBadge>
              </div>
              <p className="mt-1 text-[10px] text-fg-muted break-all">
                {tools.data.colmap.path ?? tools.data.colmap.message}
              </p>
            </div>
            <div className="rounded border border-[var(--border)] bg-elevated px-2.5 py-2">
              <div className="flex items-center justify-between gap-2">
                <span className="font-medium text-fg">Video decoding</span>
                <StatusBadge tone={tools.data.video.available ? "ok" : "warn"}>
                  {tools.data.video.available ? "Available" : "Unavailable"}
                </StatusBadge>
              </div>
              <p className="mt-1 text-[10px] text-fg-muted">
                {tools.data.video.detail || tools.data.video.backend || "No detail"}
              </p>
            </div>
          </div>
        )}
      </div>

      {/* Runtime & Workers */}
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
        <div className="space-y-1.5" data-testid="readiness-runtime">
          <h4 className="text-[11px] font-semibold uppercase tracking-wider text-fg-muted">
            Runtime Modules
          </h4>
          {verification && verification.status !== "ok" && (
            <EndpointIssueBanner label="Runtime" state={verification} />
          )}
          {verification?.status === "ok" && (
            <ul className="space-y-1 text-[11px]">
              {(verification.data?.runtime ?? []).map((item) => (
                <li
                  key={item.name}
                  className="flex items-center justify-between gap-2 rounded border border-[var(--border)] bg-elevated px-2 py-1"
                >
                  <span className="truncate font-medium text-fg" title={item.detail || item.name}>
                    {item.name}
                  </span>
                  <StatusBadge
                    tone={
                      item.status === "AVAILABLE"
                        ? "ok"
                        : item.status === "FAILED"
                          ? "error"
                          : "muted"
                    }
                  >
                    {item.status === "AVAILABLE" ? (
                      <span className="inline-flex items-center gap-1">
                        <CheckCircle2 className="h-2.5 w-2.5" aria-hidden />
                        Available
                      </span>
                    ) : (
                      item.status.toLowerCase()
                    )}
                  </StatusBadge>
                </li>
              ))}
              {(!verification.data?.runtime || verification.data.runtime.length === 0) && (
                <li className="text-[11px] text-fg-muted">No runtime modules reported.</li>
              )}
            </ul>
          )}
        </div>

        <div className="space-y-1.5" data-testid="readiness-workers">
          <h4 className="text-[11px] font-semibold uppercase tracking-wider text-fg-muted">
            Job Queue &amp; Workers
          </h4>
          {workers && workers.status !== "ok" && (
            <EndpointIssueBanner label="Workers" state={workers} />
          )}
          {workers?.status === "ok" && workers.data && (
            <dl className="grid grid-cols-2 gap-1.5 text-[11px]">
              <div className="rounded border border-[var(--border)] bg-elevated px-2 py-1">
                <dt className="text-[10px] text-fg-muted">Queued</dt>
                <dd className="font-medium text-fg">{workers.data.queue_depth}</dd>
              </div>
              <div className="rounded border border-[var(--border)] bg-elevated px-2 py-1">
                <dt className="text-[10px] text-fg-muted">Running</dt>
                <dd className="font-medium text-fg">{workers.data.running}</dd>
              </div>
              <div className="rounded border border-[var(--border)] bg-elevated px-2 py-1">
                <dt className="text-[10px] text-fg-muted">Live workers</dt>
                <dd className="font-medium text-fg">{workers.data.live_workers}</dd>
              </div>
              <div className="rounded border border-[var(--border)] bg-elevated px-2 py-1">
                <dt className="text-[10px] text-fg-muted">Stale running</dt>
                <dd className={cn("font-medium", workers.data.stale_running > 0 ? "text-warning" : "text-fg")}>
                  {workers.data.stale_running}
                </dd>
              </div>
            </dl>
          )}
        </div>
      </div>
    </section>
  );
}
