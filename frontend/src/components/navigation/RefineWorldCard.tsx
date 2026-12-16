"use client";

import { useState } from "react";
import { Loader2, Sparkles } from "lucide-react";
import { isApiError } from "@/lib/api/client";
import type { RefineWorldResponse } from "@/lib/api/refine";

interface RefineWorldCardProps {
  worldId: string;
  onRefineWorld: () => Promise<RefineWorldResponse>;
}

/**
 * Bounded evidence-driven refinement control (RERES, POST /api/worlds/{id}/refine).
 * Reports exact server outcome: either a newly committed version or an honest no-change
 * explanation including any unavailable specialist tasks.
 */
export default function RefineWorldCard({ worldId, onRefineWorld }: RefineWorldCardProps) {
  const [running, setRunning] = useState(false);
  const [resultFor, setResultFor] = useState<{ worldId: string; data: RefineWorldResponse } | null>(null);
  const [errorFor, setErrorFor] = useState<{ worldId: string; message: string } | null>(null);

  const result = resultFor && resultFor.worldId === worldId ? resultFor.data : null;
  const error = errorFor && errorFor.worldId === worldId ? errorFor.message : null;

  async function handleRun() {
    setRunning(true);
    setErrorFor(null);
    try {
      const res = await onRefineWorld();
      setResultFor({ worldId, data: res });
    } catch (e: unknown) {
      const msg = isApiError(e) ? e.describe() : e instanceof Error ? e.message : "Refinement failed.";
      setErrorFor({ worldId, message: msg });
    } finally {
      setRunning(false);
    }
  }

  return (
    <div className="space-y-1.5" data-testid="refine-world-card">
      <button
        type="button"
        onClick={handleRun}
        disabled={running}
        data-testid="refine-world-button"
        className="w-full py-1.5 rounded font-medium text-xs bg-[var(--bg-elevated)] hover:bg-[var(--border)] disabled:opacity-60 text-[var(--accent)] border border-[var(--accent)]/30 transition-colors flex items-center justify-center gap-1.5 cursor-pointer font-sans"
      >
        {running ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Sparkles className="w-3.5 h-3.5" />}
        <span>{running ? "Running bounded refinement…" : "Run bounded refinement"}</span>
      </button>

      {error && (
        <div
          role="alert"
          data-testid="refine-world-error"
          className="rounded border border-[var(--error)]/40 bg-[var(--error)]/10 px-2.5 py-2 text-[11px] text-[var(--error)] font-sans"
        >
          {error}
        </div>
      )}

      {result && (
        <div
          data-testid="refine-world-result"
          className="rounded border border-[var(--border)] bg-[var(--bg-surface)] px-2.5 py-2 text-[11px] text-[var(--text-secondary)] space-y-1 font-sans"
        >
          <div className="font-medium text-[var(--text-primary)]">
            {result.committed
              ? `Committed refinement version ${result.version_id ?? ""}`
              : `No new version committed (${result.reason ?? "no net change"})`}
          </div>
          <div className="text-[10px] font-mono text-[var(--text-tertiary)]">
            iterations: {result.report.iterations} · succeeded: {result.report.tasks_succeeded} · unavailable:{" "}
            {result.report.tasks_unavailable} · stop: {result.report.stop_reason}
          </div>
          <div className="text-[10px] text-[var(--text-tertiary)]">
            Engines: {result.report.engines_registered.length > 0 ? result.report.engines_registered.join(", ") : "built-in only (no specialist engine registered)"}
          </div>
        </div>
      )}
    </div>
  );
}
