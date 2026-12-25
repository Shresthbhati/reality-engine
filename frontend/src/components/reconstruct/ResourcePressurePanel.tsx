"use client";

import { useCallback, useEffect, useState } from "react";
import { Cpu, RefreshCw } from "lucide-react";
import { getStatus } from "@/lib/api/platform";
import type { JobAdmissionDto, ResourceSnapshotDto } from "@/lib/api/types";
import {
  buildResourcePressureView,
  type PressureLevel,
} from "@/lib/api/resource-pressure";
import { cn } from "@/lib/utils";

const LEVEL_TEXT: Record<PressureLevel, string> = {
  high: "text-error",
  elevated: "text-warning",
  normal: "text-fg-muted",
  unavailable: "text-fg-subtle",
};

const LEVEL_BORDER: Record<PressureLevel, string> = {
  high: "border-error/40 bg-error-subtle",
  elevated: "border-warning/40 bg-warning-subtle",
  normal: "border-[var(--border)] bg-surface",
  unavailable: "border-[var(--border)] bg-surface",
};

/**
 * Displays live measured RAM and VRAM pressure from GET /api/status.
 * Never invents missing values, flags stale readings, and explicitly labels
 * whole-device VRAM readings as estimates / upper bounds.
 */
export default function ResourcePressurePanel({
  active,
  compact = false,
  admission = null,
  recoveredFrom = null,
  className,
}: {
  active: boolean;
  compact?: boolean;
  admission?: JobAdmissionDto | null;
  recoveredFrom?: string | null;
  className?: string;
}) {
  const [resources, setResources] = useState<ResourceSnapshotDto | null | undefined>(undefined);
  const [error, setError] = useState<string | null>(null);
  const [nowMs, setNowMs] = useState<number>(() => Date.now());

  const load = useCallback(async () => {
    try {
      const status = await getStatus();
      setResources(status.resources ?? null);
      setError(null);
      setNowMs(Date.now());
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not read machine resources.");
    }
  }, []);

  useEffect(() => {
    let cancelled = false;
    const run = () => {
      if (!cancelled) void load();
    };
    run();
    const poll = active ? setInterval(run, 10_000) : null;
    const clock = setInterval(() => {
      if (!cancelled) setNowMs(Date.now());
    }, 10_000);
    return () => {
      cancelled = true;
      if (poll) clearInterval(poll);
      clearInterval(clock);
    };
  }, [active, load]);

  if (error && resources === undefined) {
    if (compact) return null;
    return (
      <div
        data-testid="resource-pressure"
        className={cn("rounded-md border border-[var(--border)] bg-surface px-2.5 py-1.5 text-[11px] text-fg-muted", className)}
      >
        <span>Memory readings unavailable ({error})</span>
      </div>
    );
  }

  if (resources === undefined) {
    if (compact) return null;
    return (
      <div
        data-testid="resource-pressure"
        className={cn("rounded-md border border-[var(--border)] bg-surface px-2.5 py-1.5 text-[11px] text-fg-subtle", className)}
      >
        Checking memory readings…
      </div>
    );
  }

  const view = buildResourcePressureView(resources, nowMs);

  if (compact) {
    return (
      <span
        data-testid="resource-pressure-compact"
        className={cn("inline-flex flex-wrap items-center gap-x-2 text-[11px]", LEVEL_TEXT[view.overall], className)}
        title={[view.ram.detail, view.vram.detail, view.staleReason].filter(Boolean).join(" · ") || undefined}
      >
        <Cpu className="h-3 w-3 shrink-0" aria-hidden="true" />
        <span>{view.ram.summary}</span>
        <span>
          {view.vram.summary}
          {view.vram.isEstimate ? " (whole-device est.)" : ""}
        </span>
        {view.stale && <span className="text-warning">· stale</span>}
      </span>
    );
  }

  return (
    <div
      data-testid="resource-pressure"
      className={cn("rounded-md border px-2.5 py-2 text-[11px]", LEVEL_BORDER[view.overall], className)}
    >
      <div className="flex items-center justify-between gap-2">
        <span className="inline-flex items-center gap-1.5 font-semibold text-fg">
          <Cpu className="h-3.5 w-3.5 text-fg-muted" aria-hidden="true" />
          Machine memory
        </span>
        <button
          type="button"
          onClick={() => void load()}
          aria-label="Refresh memory readings"
          className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[10px] text-fg-muted hover:bg-elevated hover:text-fg"
        >
          <RefreshCw className="h-3 w-3" aria-hidden="true" />
          Refresh
        </button>
      </div>

      <dl className="mt-1.5 space-y-1">
        <div className="flex flex-wrap items-baseline gap-x-2">
          <dt className="sr-only">RAM</dt>
          <dd className={cn("font-mono-num", LEVEL_TEXT[view.ram.level])}>{view.ram.summary}</dd>
          {view.ram.detail && <dd className="text-fg-subtle">{view.ram.detail}</dd>}
        </div>
        <div className="flex flex-wrap items-baseline gap-x-2">
          <dt className="sr-only">VRAM</dt>
          <dd className={cn("font-mono-num", LEVEL_TEXT[view.vram.level])}>{view.vram.summary}</dd>
          {view.vram.detail && <dd className="text-fg-subtle">{view.vram.detail}</dd>}
        </div>
      </dl>

      {admission && (
        <p
          data-testid="resource-admission-state"
          className={cn(
            "mt-1.5 text-[11px] leading-snug",
            admission.state === "refused"
              ? "text-error"
              : admission.state === "deferred"
                ? "text-warning"
                : "text-fg-muted",
          )}
        >
          {admission.state === "deferred"
            ? `Deferred at ${admission.stage} (waiting for memory${admission.waited_s ? `, ${admission.waited_s}s` : ""}): ${admission.reason ?? "insufficient headroom"}`
            : admission.state === "refused"
              ? `Memory admission refused at ${admission.stage}: ${admission.reason ?? "insufficient headroom"}`
              : `Admitted at ${admission.stage}${admission.waited_s ? ` after waiting ${admission.waited_s}s` : ""}`}
          {admission.vram_scope === "whole_device" && admission.free_vram_mb != null
            ? " (VRAM is whole-device estimate)"
            : ""}
        </p>
      )}

      {recoveredFrom && (
        <p className="mt-1 text-[11px] text-warning" data-testid="resource-recovered-state">
          Recovered from {recoveredFrom}; queued for retry
        </p>
      )}

      {view.stale && view.staleReason && (
        <p className="mt-1 text-[10px] text-warning" data-testid="resource-pressure-stale">
          {view.staleReason}
        </p>
      )}
    </div>
  );
}
