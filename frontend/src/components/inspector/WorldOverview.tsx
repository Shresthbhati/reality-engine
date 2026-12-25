"use client";

import {
  Download,
  House,
  Workflow,
} from "lucide-react";
import type { CamerasPayload, WorldIR } from "@/types/worldir";
import {
  anyUncalibrated,
  countWorld,
  describeWorldCounts,
  scaleSentence,
} from "@/lib/inspector/entity-facts";
import { describeScale } from "@/lib/api/scale-model";
import {
  Disclosure,
  KV,
  SectionTitle,
} from "./InspectorParts";


export function WorldOverview({
  world,
  worldId,
  activeVersion,
  onOpenRoomConstruction,
  onExport,
  loadError,
  onRetryLoad,
}: {
  world: WorldIR | null;
  cameras?: CamerasPayload | null;
  worldId: string;
  activeVersion?: string;
  onOpenRoomConstruction?: () => void;
  onExport?: (format: "worldir" | "ply" | "cameras" | "report") => void;
  loadError?: string | null;
  onRetryLoad?: () => void;
}) {
  const actionBtn =
    "w-full py-2 rounded font-medium text-xs bg-[var(--bg-elevated)] hover:bg-[var(--bg-hover)] border border-[var(--border)] text-[var(--text-primary)] transition-colors flex items-center justify-center gap-1.5 cursor-pointer";

  if (!world && loadError) {
    return (
      <div className="space-y-3 p-4 text-center text-xs text-[var(--error)]">
        <p>Couldn&apos;t load the compiled world: {loadError}</p>
        {onRetryLoad && (
          <button
            type="button"
            onClick={onRetryLoad}
            className="cursor-pointer rounded border border-[var(--error)]/40 bg-[var(--error-subtle)] px-3.5 py-1.5 text-xs text-[var(--error)] transition-colors hover:bg-[var(--error)]/20"
          >
            Retry
          </button>
        )}
      </div>
    );
  }

  if (!world) {
    return (
      <div className="space-y-3 p-4 text-center text-xs text-[var(--text-tertiary)]">
        <p>No 3D world has been built for this project yet.</p>
        {onOpenRoomConstruction && (
          <button
            type="button"
            onClick={onOpenRoomConstruction}
            className="cursor-pointer rounded bg-[var(--primary)] px-3.5 py-1.5 text-xs font-medium text-on-primary transition-colors hover:bg-[var(--primary-hover)]"
          >
            Open room construction
          </button>
        )}
      </div>
    );
  }

  const meta = world.metadata || {};
  const counts = countWorld(world.entities as never);
  const scaleView = describeScale(meta.scale);
  const scaleKind = scaleView.kind === "unknown" && anyUncalibrated(world.entities as never) ? "relative" : scaleView.kind;
  const nEnt = Object.keys(world.entities || {}).length;
  const stats: Array<[string, number]> = [
    ["Rooms", counts.rooms], ["Walls", counts.walls], ["Doors", counts.doors], ["Windows", counts.windows], ["Furniture", counts.furniture],
  ];

  return (
    <>
      <header className="shrink-0 border-b border-[var(--border)] bg-[var(--bg-surface)] px-4 py-3">
        <div className="flex items-center gap-3">
          <span aria-hidden className="grid h-10 w-10 shrink-0 place-items-center rounded-md bg-[var(--accent-subtle)] text-[var(--accent)]">
            <House className="h-5 w-5" />
          </span>
          <div className="min-w-0 flex-1">
            <h2 className="truncate text-[15px] font-semibold leading-tight text-[var(--text-primary)]">{world.name || "This world"}</h2>
            <p className="truncate text-[12px] text-[var(--text-secondary)]">Nothing selected</p>
          </div>
        </div>
      </header>

      <div className="min-h-0 flex-1 space-y-5 overflow-y-auto px-4 py-4 text-xs">
        <section aria-label="What this world is">
          <SectionTitle>What this is</SectionTitle>
          <p className="text-[13px] leading-relaxed text-[var(--text-primary)]">
            {counts.total > 0 ? `A reconstructed space with ${describeWorldCounts(counts)}.` : "A reconstructed space with nothing recognised in it yet."}
          </p>
          <p className="mt-1 text-[12px] text-[var(--text-tertiary)]">Select a wall, window or object in the 3D view to see its properties.</p>
          <dl className="mt-3 grid grid-cols-5 divide-x divide-[var(--border-subtle)] border-y border-[var(--border-subtle)]" data-testid="world-counts">
            {stats.map(([label, n]) => (
              <div key={label} className="px-1 py-2 text-center">
                <dd className={`font-mono-num text-[15px] ${n === 0 ? "text-[var(--text-tertiary)]" : "text-[var(--text-primary)]"}`}>{n}</dd>
                <dt className="text-[10px] text-[var(--text-tertiary)]">{label}</dt>
              </div>
            ))}
          </dl>
        </section>

        <section aria-label="Scale">
          <SectionTitle>Scale</SectionTitle>
          <p className="flex items-start gap-2 text-[12px] leading-relaxed text-[var(--text-secondary)]" data-scale-kind={scaleKind}>
            <span
              aria-hidden
              className="mt-1.5 h-2 w-2 shrink-0 rounded-full"
              style={{ background: scaleKind === "measured" ? "var(--conf-high)" : scaleKind === "estimated" ? "var(--warning)" : "var(--conf-unknown)" }}
            />
            <span>{scaleSentence({ kind: scaleKind })}</span>
          </p>
        </section>

        <div className="space-y-2">
          {onOpenRoomConstruction && (
            <button type="button" onClick={onOpenRoomConstruction} className={actionBtn}>
              <Workflow className="h-3.5 w-3.5 text-[var(--accent)]" />
              <span>Open room construction</span>
            </button>
          )}
          {onExport && (
            <button type="button" onClick={() => onExport("worldir")} className={actionBtn}>
              <Download className="h-3.5 w-3.5 text-[var(--accent)]" />
              <span>Export world data (JSON)</span>
            </button>
          )}
        </div>

        <Disclosure title="Details" testId="inspector-details">
          <div className="space-y-2">
            <KV k="World" v={world.id || worldId} wrap />
            {activeVersion && <KV k="Version" v={activeVersion} wrap />}
            <KV k="Items compiled" v={nEnt} />
            <KV k="Reconstruction backend" v={meta.reconstruction?.backend || "Unavailable"} />
            <KV k="Registration" v={meta.reconstruction?.registration_status || "Unavailable"} />
            <KV
              k="Cameras registered"
              v={meta.reconstruction?.cameras_registered != null ? `${meta.reconstruction.cameras_registered} / ${meta.reconstruction.cameras_input ?? "—"}` : "Unavailable"}
            />
            <KV k="Scale state" v={meta.scale?.state || "Unavailable"} />
          </div>
          {meta.scale?.note && <p className="text-[11px] leading-relaxed text-[var(--text-secondary)]">{meta.scale.note}</p>}
          {meta.depth && (
            <div className="space-y-2">
              <h4 className="text-[11px] font-medium uppercase tracking-wider text-[var(--text-tertiary)]">Depth estimation</h4>
              <KV k="Model" v={meta.depth.model || "Unavailable"} />
              <KV k="Depth maps scaled" v={meta.depth.metricized != null ? `${meta.depth.metricized} / ${meta.depth.maps ?? "—"}` : "Unavailable"} />
              {meta.depth.note && <p className="text-[11px] leading-relaxed text-[var(--text-secondary)]">{meta.depth.note}</p>}
            </div>
          )}
        </Disclosure>
      </div>
    </>
  );
}
