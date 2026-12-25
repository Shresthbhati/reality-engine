"use client";

import { AlertTriangle, Loader2, RefreshCw } from "lucide-react";
import { cn } from "@/lib/utils";

/**
 * One honest state block: loading, empty, failed, or partial. Exact wording
 * comes from spec 36 §7. Colour is never the only sign; failures use role="alert"
 * and always offer a Retry when an action is provided.
 */
export interface StateBlockProps {
  kind: "loading" | "empty" | "error" | "partial";
  title: string;
  reason?: string;
  action?: { label: string; onClick: () => void };
  className?: string;
}

export function StateBlock({ kind, title, reason, action, className }: StateBlockProps) {
  const isError = kind === "error";
  return (
    <div
      data-testid="state-block"
      role={isError ? "alert" : undefined}
      aria-live={isError ? "polite" : undefined}
      className={cn(
        "flex flex-col items-center gap-2 rounded-lg border p-4 text-sm",
        isError ? "bg-error-subtle text-error border-error" : "bg-elevated text-fg-muted border-line",
        className,
      )}
    >
      {kind === "loading" && (
        <>
          <Loader2 className="h-5 w-5 animate-spin text-accent" aria-hidden="true" />
          <p className="font-semibold text-fg">{title}</p>
        </>
      )}
      {kind === "empty" && (
        <>
          <p className="font-semibold text-fg">{title}</p>
          {reason && <p className="mt-1 text-xs text-fg-muted">{reason}</p>}
          {action && (
            <button
              type="button"
              onClick={action.onClick}
              className="mt-2 h-8 rounded border border-accent px-3 text-xs font-semibold text-accent hover:bg-accent/10"
            >
              {action.label}
            </button>
          )}
        </>
      )}
      {kind === "error" && (
        <>
          <AlertTriangle className="h-5 w-5 shrink-0" aria-hidden="true" />
          <div className="text-center">
            <p className="font-semibold text-fg">{title}</p>
            {reason && <p className="mt-1 text-xs text-error">{reason}</p>}
          </div>
          {action && (
            <button
              type="button"
              onClick={action.onClick}
              className="mt-2 h-8 rounded border border-error px-3 text-xs font-semibold text-error hover:bg-error/10"
            >
              {action.label}
            </button>
          )}
        </>
      )}
      {kind === "partial" && (
        <>
          <RefreshCw className="h-5 w-5 shrink-0 text-accent" aria-hidden="true" />
          <div className="text-center">
            <p className="font-semibold text-fg">{title}</p>
            {reason && <p className="mt-1 text-xs text-fg-muted">{reason}</p>}
          </div>
          {action && (
            <button
              type="button"
              onClick={action.onClick}
              className="mt-2 h-8 rounded border border-accent px-3 text-xs font-semibold text-accent hover:bg-accent/10"
            >
              {action.label}
            </button>
          )}
        </>
      )}
    </div>
  );
}
