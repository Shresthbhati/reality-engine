/**
 * PropertiesTab (spec 36 §4): the read-only identity card — provenance,
 * classification, static attributes, container interior and linked items.
 * Never offers a write path; editing lives behind the shared "Correct"
 * toolbar button.
 */
"use client";

import { Check, AlertTriangle } from "lucide-react";
import { EntityChip } from "../InspectorParts";
import { InspectorAttributes } from "../InspectorAttributes";
import { InspectorContainerInterior } from "../InspectorContainerInterior";
import { buildIdentityEvidence } from "@/lib/viewport/identity-model";
import type { Entity } from "@/types/worldir";
import type { WorldIR } from "@/types/worldir";
import type { CamerasPayload } from "@/types/worldir";

export interface PropertiesTabProps {
  world: WorldIR | null;
  cameras: CamerasPayload | null;
  worldId: string;
  entity: Entity;
  onSelectEntity: (id: string | null) => void;
  onFrameEntity?: (id: string) => void;
}

export function PropertiesTab({
  world,
  cameras,
  worldId,
  entity,
  onSelectEntity,
  onFrameEntity,
}: PropertiesTabProps) {
  const entities = (world?.entities ?? {}) as Record<string, Entity>;
  const kind = (() => {
    const t = entity.type;
    if (["room", "wall", "window", "door", "floor", "ceiling", "furniture"].includes(t)) return t as any;
    return "other";
  })();

  const id = buildIdentityEvidence(entity.custom_properties);
  const ambiguous = id.state === "ambiguous";
  const Icon = ambiguous ? AlertTriangle : Check;

  return (
    <div className="space-y-5">
      {/* Identity / provenance */}
      {id.state !== "not_recorded" && (
        <section aria-label="Identity">
          <p
            role="status"
            className="flex items-center gap-1.5 text-[12px]"
            style={{ color: ambiguous ? "var(--warning)" : "var(--text-secondary)" }}
          >
            <Icon className="h-3.5 w-3.5 shrink-0" aria-hidden />
            {id.text}
          </p>
        </section>
      )}

      {/* Recorded attributes */}
      <section aria-label="Attributes">
        <InspectorAttributes
          attributes={
            ((entity.custom_properties?.attributes as Record<string, unknown>) ||
              (entity.custom_properties?.attribute_hypotheses as Record<string, unknown>)) ??
            null
          }
        />
      </section>

      {/* Container interior (rooms contain members) */}
      {kind === "room" && (
        <section aria-label="Members">
          <InspectorContainerInterior
            entity={entity}
            entities={entities}
            onCommitCorrection={undefined}
            onSelectEntity={(id) => {
              onSelectEntity(id);
              onFrameEntity?.(id);
            }}
          />
        </section>
      )}

      {/* Linked chips */}
      {(() => {
        const related = entity.custom_properties?.related_ids;
        if (!Array.isArray(related)) return null;
        const ids = related.filter((x): x is string => typeof x === "string" && !!entities[x]);
        if (ids.length === 0) return null;
        return (
          <section aria-label="Linked items">
            <div className="space-y-2">
              {ids.map((id) => (
                <div
                  key={id}
                  className="flex items-center gap-2 rounded border border-[var(--border)] bg-[var(--bg-elevated)] px-2.5 py-1.5"
                >
                  <EntityChip
                    key={id}
                    label={id}
                    hint={`Show ${id}`}
                    onClick={() => {
                      onSelectEntity(id);
                      onFrameEntity?.(id);
                    }}
                  />
                </div>
              ))}
            </div>
          </section>
        );
      })()}
    </div>
  );
}
