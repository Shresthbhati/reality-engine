"use client";

import { useState } from "react";
import { Tag, CheckCircle2, HelpCircle, User } from "lucide-react";
import type { Entity } from "@/types/worldir";
import { cropUrl, parseAttributes, type AttributeBasis } from "@/lib/inspector/parts-attributes-model";
import { Disclosure } from "./InspectorParts";

const BASIS_BADGES: Record<AttributeBasis, { label: string; bg: string; text: string; icon: typeof Tag }> = {
  visual: { label: "Observed", bg: "bg-[var(--accent-subtle)]", text: "text-[var(--accent)]", icon: CheckCircle2 },
  ocr: { label: "Read from text", bg: "bg-[var(--accent-subtle)]", text: "text-[var(--accent)]", icon: CheckCircle2 },
  "visual+ocr": { label: "Observed + text", bg: "bg-[var(--accent-subtle)]", text: "text-[var(--accent)]", icon: CheckCircle2 },
  user_stated: { label: "User stated", bg: "bg-[var(--info-subtle)]", text: "text-[var(--info)]", icon: User },
  conflict: { label: "Conflict", bg: "bg-[var(--warning-subtle)]", text: "text-[var(--warning)]", icon: HelpCircle },
  not_recorded: { label: "Basis not recorded", bg: "bg-[var(--warning-subtle)]", text: "text-[var(--warning)]", icon: Tag },
  unknown: { label: "Not seen", bg: "bg-[var(--border-subtle)]", text: "text-[var(--text-tertiary)]", icon: HelpCircle },
};

/** The recorded photo crop behind a value. 404 (no photo or box recorded) is said in words, never replaced by another image. */
function EvidenceCrop({ src, label }: { src: string; label: string }) {
  const [failed, setFailed] = useState(false);
  if (failed) return <p className="text-[10px] text-[var(--text-tertiary)]">No photo crop recorded</p>;
  return (
    // eslint-disable-next-line @next/next/no-img-element
    <img
      src={src}
      alt={`Photo crop for ${label}`}
      loading="lazy"
      onError={() => setFailed(true)}
      className="max-h-24 max-w-full rounded border border-[var(--border)]"
    />
  );
}

export function InspectorAttributes({
  entity,
  worldId,
  version,
  testId = "inspector-attributes",
}: {
  entity: Entity;
  worldId: string;
  version?: string;
  testId?: string;
}) {
  const rows = parseAttributes(entity);

  if (rows.length === 0) {
    return (
      <Disclosure title="Attributes" testId={testId}>
        <p className="text-[12px] leading-relaxed text-[var(--text-tertiary)]">
          No attributes identified for this entity.
        </p>
      </Disclosure>
    );
  }

  return (
    <Disclosure title={`Attributes (${rows.length})`} testId={testId}>
      <ul className="divide-y divide-[var(--border-subtle)]">
        {rows.map((attr) => {
          const badge = BASIS_BADGES[attr.basis];
          const BadgeIcon = badge.icon;
          const label = attr.name.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());

          return (
            <li key={attr.name} className="py-2.5 space-y-1.5 text-[12px]">
              <div className="flex items-center justify-between gap-2">
                <span className="font-medium text-[var(--text-secondary)]">{label}</span>
                <span
                  className={`inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[10px] font-medium ${badge.bg} ${badge.text}`}
                  title={`Evidence basis: ${attr.basis.replace("_", " ")}`}
                >
                  <BadgeIcon className="h-3 w-3" aria-hidden />
                  {badge.label}
                </span>
              </div>

              <div className="flex items-baseline justify-between gap-3">
                <span
                  className={attr.value === null
                    ? "text-[11px] italic text-[var(--text-tertiary)]"
                    : "font-mono-num font-medium text-[var(--text-primary)]"}
                >
                  {attr.displayValue}
                </span>
                {attr.confidence !== null && (
                  <span className="text-[10px] text-[var(--text-tertiary)] font-mono-num">
                    {(attr.confidence * 100).toFixed(0)}% conf
                  </span>
                )}
              </div>

              {attr.basis !== "unknown" && attr.obsIds.length > 0 && (
                <EvidenceCrop key={cropUrl(worldId, attr.obsIds[0], version)} src={cropUrl(worldId, attr.obsIds[0], version)} label={label} />
              )}
            </li>
          );
        })}
      </ul>
    </Disclosure>
  );
}

export default InspectorAttributes;
