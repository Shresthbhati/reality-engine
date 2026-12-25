"use client";

import { useTransition } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { AlertTriangle, CircleAlert, Inbox, Loader2 } from "lucide-react";

export type StateBlockKind = "loading" | "empty" | "error" | "partial";

export interface StateBlockAction {
  label: string;
  onClick?: () => void;
  href?: string;
}

export interface StateBlockProps {
  kind: StateBlockKind;
  title: string;
  reason?: string;
  action?: StateBlockAction;
  className?: string;
}

const KIND_CONFIG: Record<
  StateBlockKind,
  {
    icon: typeof Loader2;
    container: string;
    iconClass: string;
    titleClass: string;
    reasonClass: string;
    actionClass: string;
    spin?: boolean;
  }
> = {
  loading: {
    icon: Loader2,
    container: "border border-line bg-surface text-fg-muted",
    iconClass: "text-accent",
    titleClass: "text-fg",
    reasonClass: "text-fg-muted",
    actionClass: "border border-line bg-elevated text-fg hover:bg-hover",
    spin: true,
  },
  empty: {
    icon: Inbox,
    container: "border border-line-subtle bg-surface text-fg-muted",
    iconClass: "text-fg-subtle",
    titleClass: "text-fg",
    reasonClass: "text-fg-muted",
    actionClass: "bg-primary text-on-primary hover:bg-primary-hover",
  },
  error: {
    icon: AlertTriangle,
    container: "border border-error/40 bg-error-subtle text-error",
    iconClass: "text-error",
    titleClass: "text-error",
    reasonClass: "text-error",
    actionClass: "border border-error bg-transparent text-error hover:bg-hover",
  },
  partial: {
    icon: CircleAlert,
    container: "border border-warning/40 bg-warning-subtle text-warning",
    iconClass: "text-warning",
    titleClass: "text-warning",
    reasonClass: "text-warning",
    actionClass: "border border-warning bg-transparent text-warning hover:bg-hover",
  },
};

const ACTION_BASE =
  "mt-2 inline-flex h-8 shrink-0 items-center justify-center rounded-md px-3 text-xs font-semibold transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent";

/**
 * Shared state block for loading, empty, error, and partial UI states.
 * Follows docs/blueprint/36_UI_SPEC.md section 7.
 */
export default function StateBlock({ kind, title, reason, action, className = "" }: StateBlockProps) {
  const cfg = KIND_CONFIG[kind];
  const Icon = cfg.icon;
  const role = kind === "error" ? "alert" : kind === "loading" || kind === "partial" ? "status" : undefined;
  const ariaLive = kind === "loading" ? "polite" : undefined;

  return (
    <div
      role={role}
      aria-live={ariaLive}
      className={`flex items-start gap-2.5 rounded-lg p-3.5 text-sm ${cfg.container} ${className}`.trim()}
    >
      <Icon
        className={`mt-0.5 h-4 w-4 shrink-0 ${cfg.iconClass} ${cfg.spin ? "animate-spin" : ""}`.trim()}
        aria-hidden="true"
      />
      <div className="min-w-0 flex-1">
        <p className={`font-medium ${cfg.titleClass}`}>{title}</p>
        {reason ? <p className={`mt-0.5 break-words text-xs ${cfg.reasonClass}`}>{reason}</p> : null}
        {action ? (
          action.onClick ? (
            <button type="button" onClick={action.onClick} className={`${ACTION_BASE} ${cfg.actionClass}`}>
              {action.label}
            </button>
          ) : action.href ? (
            <Link href={action.href} className={`${ACTION_BASE} ${cfg.actionClass}`}>
              {action.label}
            </Link>
          ) : null
        ) : null}
      </div>
    </div>
  );
}

/**
 * Server-Component-friendly wrapper for error states whose Retry triggers `router.refresh()`.
 */
export function RefreshRetryBlock({
  title,
  reason,
  loadingTitle,
  className,
}: {
  title: string;
  loadingTitle: string;
  reason?: string;
  className?: string;
}) {
  const router = useRouter();
  // router.refresh() reports nothing by itself; the transition shows that Retry is really asking again.
  const [pending, startTransition] = useTransition();
  if (pending) return <StateBlock kind="loading" title={loadingTitle} className={className} />;
  return (
    <StateBlock
      kind="error"
      title={title}
      reason={reason}
      action={{ label: "Retry", onClick: () => startTransition(() => router.refresh()) }}
      className={className}
    />
  );
}
