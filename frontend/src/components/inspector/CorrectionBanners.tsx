"use client";

import {
  Check,
  GitBranch,
  X,
  AlertTriangle,
} from "lucide-react";

export function CorrectionBanners({
  commitError,
  commitIsStale,
  setCommitError,
  setCommitIsStale,
  committedVersionResult,
  setCommittedVersionResult,
  setCommittedSuccess,
  onVersionMutated,
  onOpenDiff,
}: {
  commitError: string | null;
  commitIsStale: boolean;
  setCommitError: (v: string | null) => void;
  setCommitIsStale: (v: boolean) => void;
  committedVersionResult: { version_id: string; parent_version_id?: string; duplicate?: boolean } | null;
  setCommittedVersionResult: (v: null) => void;
  setCommittedSuccess: (v: boolean) => void;
  onVersionMutated?: () => void;
  onOpenDiff?: (base?: string, head?: string) => void;
}) {
  return (
    <>
      {/* Commit Failure Error Banner */}
      {commitError && (
        <div
          role="alert"
          data-testid={commitIsStale ? "stale-version-warning" : "commit-error-banner"}
          className={`p-3 rounded-lg border space-y-2 text-xs ${
            commitIsStale
              ? "border-[var(--warning)]/50 bg-[var(--warning-subtle)]"
              : "border-[var(--error)]/40 bg-[var(--error-subtle)]"
          }`}
        >
          <div className="flex items-center justify-between">
            <span className={`flex items-center gap-1.5 font-semibold ${commitIsStale ? "text-[var(--warning)]" : "text-[var(--error)]"}`}>
              <AlertTriangle className="w-3.5 h-3.5" />
              <span>{commitIsStale ? "Stale version conflict" : "Correction failed"}</span>
            </span>
            <button
              type="button"
              aria-label="Dismiss error"
              onClick={() => {
                setCommitError(null);
                setCommitIsStale(false);
              }}
              className="text-[var(--text-secondary)] hover:text-[var(--text-primary)] cursor-pointer"
            >
              <X className="w-3 h-3" />
            </button>
          </div>
          <p className="text-[11px] text-[var(--text-primary)] font-mono">{commitError}</p>
          {commitIsStale && onVersionMutated && (
            <button
              type="button"
              onClick={() => {
                setCommitError(null);
                setCommitIsStale(false);
                onVersionMutated();
              }}
              className="w-full py-1.5 rounded bg-[var(--warning)]/20 hover:bg-[var(--warning)]/30 text-[var(--warning)] border border-[var(--warning)]/40 text-xs font-medium cursor-pointer"
            >
              Reload latest version
            </button>
          )}
        </div>
      )}

      {/* Post-Commit WorldStore Version Banner */}
      {committedVersionResult && (
        <div className={`p-3 rounded-lg border space-y-2 text-xs ${
          committedVersionResult.duplicate
            ? "border-[var(--warning)]/40 bg-[var(--warning-subtle)]"
            : "border-[var(--success)]/40 bg-[var(--success-subtle)]"
        }`}>
          <div className="flex items-center justify-between">
            <span className={`flex items-center gap-1.5 font-semibold ${
              committedVersionResult.duplicate ? "text-[var(--warning)]" : "text-[var(--success)]"
            }`}>
              {committedVersionResult.duplicate ? <AlertTriangle className="w-3.5 h-3.5" /> : <Check className="w-3.5 h-3.5" />}
              <span>{committedVersionResult.duplicate ? "No change: identical to the current version" : "Correction saved"}</span>
            </span>
            <button
              type="button"
              aria-label="Dismiss saved banner"
              onClick={() => {
                setCommittedVersionResult(null);
                setCommittedSuccess(false);
              }}
              className="text-[var(--text-secondary)] hover:text-[var(--text-primary)] cursor-pointer"
            >
              <X className="w-3 h-3" />
            </button>
          </div>
          <div className="text-[11px] font-mono text-[var(--text-primary)] space-y-0.5">
            <div>{committedVersionResult.duplicate ? "Current version" : "Version"}: <span className="text-[var(--accent)] font-semibold">{committedVersionResult.version_id}</span></div>
            {!committedVersionResult.duplicate && committedVersionResult.parent_version_id && (
              <div className="text-[10px] text-[var(--text-secondary)]">Parent: {committedVersionResult.parent_version_id}</div>
            )}
          </div>
          {onOpenDiff && !committedVersionResult.duplicate && (
            <button
              type="button"
              onClick={() => onOpenDiff(committedVersionResult.parent_version_id, committedVersionResult.version_id)}
              className="w-full py-1.5 rounded bg-[var(--accent)]/20 hover:bg-[var(--accent)]/30 text-[var(--accent)] border border-[var(--accent)]/40 text-xs font-mono flex items-center justify-center gap-1.5 cursor-pointer font-medium"
            >
              <GitBranch className="w-3.5 h-3.5" />
              <span>See what changed</span>
            </button>
          )}
        </div>
      )}
    </>
  );
}
