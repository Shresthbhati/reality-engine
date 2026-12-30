"use client";

import { useState, useEffect, type Dispatch, type SetStateAction } from "react";
import { getStudioHistory } from "@/lib/viewport/history-stack";
import { buildTransformPayload, positionOf } from "@/lib/inspector/pose";
import {
  Check,
  Eye,
  Sliders,
  X,
} from "lucide-react";
import type { Entity, WorldIR } from "@/types/worldir";

import { CorrectionActions, isStaleVersionError } from "./CorrectionActions";
import { CorrectionBanners } from "./CorrectionBanners";
import { CorrectionFields } from "./CorrectionFields";

export function CorrectionForm({
  world,
  worldId,
  activeVersion,
  entity,
  conf,
  pos,
  onSelectEntity,
  onCommitCorrection,
  onVersionMutated,
  isHistoricalVersion,
  onOpenDiff,
  isEditing,
  setIsEditing,
  isPreviewing,
  setIsPreviewing,
  dimensionEntries,
  dimensionProp,
  setDimensionProp,
}: {
  world: WorldIR | null;
  worldId: string;
  activeVersion?: string;
  entity: Entity;
  conf: number | null;
  pos: ReturnType<typeof positionOf>;
  onSelectEntity: (id: string | null) => void;
  onCommitCorrection?: (
    entityId: string,
    changes: Record<string, unknown>,
    commitMessage: string
  ) => Promise<{ version_id: string; parent_version_id?: string; world_id?: string } | void>;
  onVersionMutated?: () => void;
  isHistoricalVersion: boolean;
  onOpenDiff?: (base?: string, head?: string) => void;
  isEditing: boolean;
  setIsEditing: (v: boolean) => void;
  isPreviewing: boolean;
  setIsPreviewing: (v: boolean) => void;
  dimensionEntries: [string, { value?: number; unit?: string; state?: string }][];
  dimensionProp: string;
  setDimensionProp: Dispatch<SetStateAction<string>>;
}) {
  const [posX, setPosX] = useState(pos?.x !== undefined ? String(pos.x) : "");
  const [posY, setPosY] = useState(pos?.y !== undefined ? String(pos.y) : "");
  const [posZ, setPosZ] = useState(pos?.z !== undefined ? String(pos.z) : "");

  useEffect(() => {
    const frame = requestAnimationFrame(() => {
      setPosX(pos?.x !== undefined ? String(pos.x) : "");
      setPosY(pos?.y !== undefined ? String(pos.y) : "");
      setPosZ(pos?.z !== undefined ? String(pos.z) : "");
    });
    return () => cancelAnimationFrame(frame);
  }, [entity.id, pos?.x, pos?.y, pos?.z]);

  useEffect(() => {
    const handleHistory = (e: Event) => {
      const customEvent = e as CustomEvent;
      if (customEvent.detail?.item?.entityId === entity.id) {
        const after = customEvent.detail.action === "undo" ? customEvent.detail.item.before : customEvent.detail.item.after;
        if (after && typeof after === "object" && "x" in after) {
          setPosX(String(after.x));
          setPosY(String(after.y));
          setPosZ(String(after.z));
        }
      }
    };
    window.addEventListener("history-state-changed", handleHistory);
    return () => window.removeEventListener("history-state-changed", handleHistory);
  }, [entity.id]);
  // Multi-mode Correction Form State
  const [editedType, setEditedType] = useState(entity.type);
  // A blank field means "leave the recorded confidence alone" -- it is never
  // substituted with a default, so a correction cannot invent a measurement.
  const [editedConfidence, setEditedConfidence] = useState(
    conf === null ? "" : String(conf)
  );
  const parsedConfidence =
    editedConfidence.trim() === "" ? null : Number(editedConfidence);
  const confidenceIsValid =
    parsedConfidence !== null && Number.isFinite(parsedConfidence) && parsedConfidence > 0 && parsedConfidence <= 1;
  const confidenceChange =
    conf !== null && confidenceIsValid && parsedConfidence !== conf
      ? { confidence: parsedConfidence }
      : {};
  const [editedLabels, setEditedLabels] = useState((entity.semantic_labels || []).join(", "));
  const [editedBoundaryIds, setEditedBoundaryIds] = useState<string[]>(
    Array.isArray(entity.custom_properties?.boundary_element_ids)
      ? (entity.custom_properties.boundary_element_ids as string[])
      : Array.isArray(entity.custom_properties?.wall_ids)
      ? (entity.custom_properties.wall_ids as string[])
      : []
  );
  const [editedConnectedRoomIds, setEditedConnectedRoomIds] = useState<string[]>(
    Array.isArray(entity.custom_properties?.connected_room_ids)
      ? (entity.custom_properties.connected_room_ids as string[])
      : []
  );
  const [editedConnectedLevelIds, setEditedConnectedLevelIds] = useState<string[]>(
    Array.isArray(entity.custom_properties?.connected_level_ids)
      ? (entity.custom_properties.connected_level_ids as string[])
      : Array.isArray(entity.custom_properties?.storey_ids)
      ? (entity.custom_properties.storey_ids as string[])
      : []
  );
  const [selectedWallToAdd, setSelectedWallToAdd] = useState<string>("");
  const [selectedRoomToAdd, setSelectedRoomToAdd] = useState<string>("");
  const [selectedLevelToAdd, setSelectedLevelToAdd] = useState<string>("");

  const initialCorrectionTab =
    entity.type === "room"
      ? "boundary"
      : entity.type === "corridor"
      ? "connected_rooms"
      : entity.type === "door" || entity.type === "window"
      ? "opening"
      : entity.type === "stairs" || entity.type === "stair"
      ? "stair_levels"
      : "classification";
  const [correctionTab, setCorrectionTab] = useState<string>(initialCorrectionTab);

  const [commitMessage, setCommitMessage] = useState(`Review & verify ${entity.id}`);
  const [dimensionValue, setDimensionValue] = useState<string>("");
  const selectedDim = dimensionEntries.find(([k]) => k === dimensionProp)?.[1];
  const dimensionIsValid = dimensionValue.trim() !== "" && Number(dimensionValue) > 0 && Number.isFinite(Number(dimensionValue));
  const [submitting, setSubmitting] = useState(false);
  const [committedSuccess, setCommittedSuccess] = useState(false);
  const [committedVersionResult, setCommittedVersionResult] = useState<{
    version_id: string;
    parent_version_id?: string;
    duplicate?: boolean;
  } | null>(null);
  const [commitError, setCommitError] = useState<string | null>(null);
  const [commitIsStale, setCommitIsStale] = useState(false);
  const [pendingSplitAxis, setPendingSplitAxis] = useState<"x" | "y" | "z" | null>(null);
  const [selectedHostWallId, setSelectedHostWallId] = useState<string>(
    typeof entity.custom_properties?.host_wall_id === "string" ? entity.custom_properties.host_wall_id : "",
  );
  const handleTogglePreview = () => {
    if (isPreviewing) {
      window.dispatchEvent(new CustomEvent("clear-correction-preview"));
      setIsPreviewing(false);
    } else {
      window.dispatchEvent(
        new CustomEvent("preview-correction", {
          detail: {
            entityId: entity.id,
            type: editedType,
            // Preview shows the real recorded confidence; an unset field
            // previews the entity as it is, not as 50%.
            confidence: confidenceIsValid ? parsedConfidence : conf,
          },
        })
      );
      setIsPreviewing(true);
    }
  };

  const handleSaveCorrection = async (overrideMode?: string) => {
    if (!onCommitCorrection) return;
    setSubmitting(true);
    setCommitError(null);
    setCommitIsStale(false);
    window.dispatchEvent(new CustomEvent("clear-correction-preview"));
    setIsPreviewing(false);
    try {
      const mode = overrideMode || correctionTab;
      let payload: Record<string, unknown> = {};
      let pushUndo: (() => void) | null = null;

      if (mode === "boundary") {
        payload = { boundary_element_ids: editedBoundaryIds };
      } else if (mode === "connected_rooms") {
        payload = {
          type: editedType,
          connected_room_ids: editedConnectedRoomIds,
          ...confidenceChange,
        };
      } else if (mode === "opening") {
        payload = {
          type: editedType,
          ...confidenceChange,
        };
      } else if (mode === "stair_levels") {
        payload = {
          connected_level_ids: editedConnectedLevelIds,
        };
      } else if (mode === "transform") {
        const x = Number(posX);
        const y = Number(posY);
        const z = Number(posZ);
        if (Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z)) {
          payload = {
            // The API accepts exactly {position, rotation(unit quaternion)}; a real entity transform is matrix-shaped.
            transform: buildTransformPayload({ x, y, z }, entity.transform),
            ...confidenceChange,
          };
          const prevPos = pos ? { x: pos.x, y: pos.y, z: pos.z } : { x: 0, y: 0, z: 0 };
          // Recorded only after the commit succeeds, so a failed commit leaves no undo entry.
          pushUndo = () => getStudioHistory(worldId).push({
            type: "transform",
            description: `Move ${entity.id} to (${x.toFixed(2)}, ${y.toFixed(2)}, ${z.toFixed(2)})`,
            entityId: entity.id,
            before: prevPos,
            after: { x, y, z },
            // /commit stores no WorldEditCommand, so undo restores this view only.
            remote: false,
            apply: (st: { x: number; y: number; z: number }) => {
              setPosX(String(st.x));
              setPosY(String(st.y));
              setPosZ(String(st.z));
              window.dispatchEvent(
                new CustomEvent("preview-correction", {
                  detail: {
                    entityId: entity.id,
                    transform: { position: st },
                  },
                })
              );
            },
          });
        }
      } else {
        payload = {
          type: editedType,
          ...confidenceChange,
          semantic_labels: editedLabels.split(",").map((s) => s.trim()).filter(Boolean),
        };
      }
      if (dimensionProp && dimensionIsValid) {
        payload.user_correction = {
          entity_id: entity.id,
          property: dimensionProp,
          value: Number(dimensionValue),
          note: commitMessage,
        };
      }

      const res = await onCommitCorrection(entity.id, payload, commitMessage);
      pushUndo?.();
      if (res && typeof res === "object" && "version_id" in res) {
        setCommittedVersionResult({
          version_id: res.version_id,
          parent_version_id: (res as { parent_version_id?: string }).parent_version_id,
          duplicate: (res as { duplicate?: boolean }).duplicate === true,
        });
      }
      setCommittedSuccess(true);
      setIsEditing(false);
    } catch (e) {
      console.error("Commit failed", e);
      const stale = isStaleVersionError(e);
      setCommitIsStale(stale);
      setCommitError(
        stale
          ? "Your view is out of date: a newer version of this world was committed. Reload the latest version before saving corrections."
          : e instanceof Error
          ? e.message
          : "Correction commit failed.",
      );
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <>
      <CorrectionBanners
        commitError={commitError}
        commitIsStale={commitIsStale}
        setCommitError={setCommitError}
        setCommitIsStale={setCommitIsStale}
        committedVersionResult={committedVersionResult}
        setCommittedVersionResult={setCommittedVersionResult}
        setCommittedSuccess={setCommittedSuccess}
        onVersionMutated={onVersionMutated}
        onOpenDiff={onOpenDiff}
      />

      {/* Review / Architectural Correction Panel */}
      {isEditing && (
        <div className="p-3 rounded-lg border border-[var(--accent)]/40 bg-[var(--bg-surface)] space-y-3">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-[var(--accent)] flex items-center gap-1.5">
              <Sliders className="w-3.5 h-3.5" />
              <span>Correct this item</span>
            </span>
            <button
              type="button"
              aria-label="Close correction panel"
              onClick={() => {
                if (isPreviewing) {
                  window.dispatchEvent(new CustomEvent("clear-correction-preview"));
                  setIsPreviewing(false);
                }
                setIsEditing(false);
              }}
              className="text-[var(--text-secondary)] hover:text-[var(--text-primary)] cursor-pointer"
            >
              <X className="w-3 h-3" />
            </button>
          </div>

          {/* Submode Selection Tabs */}
          <div className="flex items-center gap-1 border-b border-[var(--border-subtle)] pb-2 overflow-x-auto text-[10px]">
            <button
              type="button"
              onClick={() => setCorrectionTab("transform")}
              className={`px-2 py-0.5 rounded font-mono transition-colors cursor-pointer ${
                correctionTab === "transform"
                  ? "bg-[var(--accent)]/20 text-[var(--accent)] border border-[var(--accent)]/40 font-semibold"
                  : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
              }`}
            >
              Position & Geometry
            </button>
            {(entity.type === "room" || entity.id.startsWith("room")) && (
              <>
                <button
                  type="button"
                  onClick={() => setCorrectionTab("boundary")}
                  className={`px-2 py-0.5 rounded font-mono transition-colors cursor-pointer ${
                    correctionTab === "boundary"
                      ? "bg-[var(--accent)]/20 text-[var(--accent)] border border-[var(--accent)]/40 font-semibold"
                      : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                  }`}
                >
                  Room Boundaries ({editedBoundaryIds.length})
                </button>
                <button
                  type="button"
                  onClick={() => setCorrectionTab("classification")}
                  className={`px-2 py-0.5 rounded font-mono transition-colors cursor-pointer ${
                    correctionTab === "classification"
                      ? "bg-[var(--accent)]/20 text-[var(--accent)] border border-[var(--accent)]/40 font-semibold"
                      : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                  }`}
                >
                  Classification
                </button>
              </>
            )}

            {(entity.type === "corridor" || entity.id.startsWith("corridor")) && (
              <>
                <button
                  type="button"
                  onClick={() => setCorrectionTab("connected_rooms")}
                  className={`px-2 py-0.5 rounded font-mono transition-colors cursor-pointer ${
                    correctionTab === "connected_rooms"
                      ? "bg-[var(--accent)]/20 text-[var(--accent)] border border-[var(--accent)]/40 font-semibold"
                      : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                  }`}
                >
                  Connected Rooms ({editedConnectedRoomIds.length})
                </button>
                <button
                  type="button"
                  onClick={() => setCorrectionTab("classification")}
                  className={`px-2 py-0.5 rounded font-mono transition-colors cursor-pointer ${
                    correctionTab === "classification"
                      ? "bg-[var(--accent)]/20 text-[var(--accent)] border border-[var(--accent)]/40 font-semibold"
                      : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                  }`}
                >
                  Classification
                </button>
              </>
            )}

            {(entity.type === "door" || entity.type === "window") && (
              <button
                type="button"
                onClick={() => setCorrectionTab("opening")}
                className="px-2 py-0.5 rounded font-mono bg-[var(--accent)]/20 text-[var(--accent)] border border-[var(--accent)]/40 font-semibold"
              >
                Opening Classification
              </button>
            )}

            {(entity.type === "stairs" || entity.type === "stair" || entity.id.startsWith("stair")) && (
              <button
                type="button"
                onClick={() => setCorrectionTab("stair_levels")}
                className="px-2 py-0.5 rounded font-mono bg-[var(--accent)]/20 text-[var(--accent)] border border-[var(--accent)]/40 font-semibold"
              >
                Connected Levels ({editedConnectedLevelIds.length})
              </button>
            )}

            {entity.type !== "room" &&
              !entity.id.startsWith("room") &&
              entity.type !== "corridor" &&
              !entity.id.startsWith("corridor") &&
              entity.type !== "door" &&
              entity.type !== "window" &&
              entity.type !== "stairs" &&
              entity.type !== "stair" &&
              !entity.id.startsWith("stair") && (
                <button
                  type="button"
                  onClick={() => setCorrectionTab("classification")}
                  className="px-2 py-0.5 rounded font-mono bg-[var(--accent)]/20 text-[var(--accent)] border border-[var(--accent)]/40 font-semibold"
                >
                  Classification
                </button>
              )}
          </div>

          <CorrectionFields
            world={world}
            entity={entity}
            pos={pos}
            correctionTab={correctionTab}
            posX={posX}
            posY={posY}
            posZ={posZ}
            setPosX={setPosX}
            setPosY={setPosY}
            setPosZ={setPosZ}
            editedType={editedType}
            setEditedType={setEditedType}
            editedLabels={editedLabels}
            setEditedLabels={setEditedLabels}
            editedBoundaryIds={editedBoundaryIds}
            setEditedBoundaryIds={setEditedBoundaryIds}
            editedConnectedRoomIds={editedConnectedRoomIds}
            setEditedConnectedRoomIds={setEditedConnectedRoomIds}
            editedConnectedLevelIds={editedConnectedLevelIds}
            setEditedConnectedLevelIds={setEditedConnectedLevelIds}
            selectedWallToAdd={selectedWallToAdd}
            setSelectedWallToAdd={setSelectedWallToAdd}
            selectedRoomToAdd={selectedRoomToAdd}
            setSelectedRoomToAdd={setSelectedRoomToAdd}
            selectedLevelToAdd={selectedLevelToAdd}
            setSelectedLevelToAdd={setSelectedLevelToAdd}
          />

          {/* F6: correct a measured dimension with a real one (VERIFIED, survives rebuilds) */}
          {dimensionEntries.length > 0 && (
            <div className="space-y-1 rounded border border-[var(--border)] p-2" data-testid="verified-dimension">
              <div className="flex items-center justify-between">
                <span className="text-[10px] font-semibold uppercase tracking-wider text-[var(--text-secondary)]">Verified dimension</span>
                <span className="text-[10px] text-[var(--text-tertiary)]">tape-measured</span>
              </div>
              <div className="flex gap-1.5">
                <select
                  aria-label="Dimension property"
                  value={dimensionProp}
                  onChange={(e) => setDimensionProp(e.target.value)}
                  className="h-7 min-w-0 flex-1 rounded border border-[var(--border)] bg-[var(--bg-surface)] px-1 text-[11px] text-[var(--text-primary)] focus:border-[var(--accent)] focus:outline-none"
                >
                  {dimensionEntries.map(([k, v]) => (
                    <option key={k} value={k}>{k} ({v.unit ?? "?"})</option>
                  ))}
                </select>
                <input
                  type="number"
                  min="0"
                  step="0.001"
                  aria-label="Verified dimension value"
                  value={dimensionValue}
                  onChange={(e) => setDimensionValue(e.target.value)}
                  placeholder={selectedDim?.value !== undefined ? selectedDim.value.toFixed(3) : "real value"}
                  className="h-7 w-24 rounded border border-[var(--border)] bg-[var(--bg-surface)] px-1.5 text-[11px] text-[var(--text-primary)] placeholder:text-[var(--text-tertiary)] focus:border-[var(--accent)] focus:outline-none"
                />
                <span className="flex h-7 items-center text-[10px] text-[var(--text-secondary)]">{selectedDim?.unit ?? ""}</span>
              </div>
              <p className="text-[10px] leading-snug text-[var(--text-tertiary)]">
                {dimensionValue.trim() === ""
                  ? "Leave blank to keep the measured value. A typed value is marked VERIFIED and replayed after a rebuild."
                  : "This value will be marked VERIFIED (user-entered), not measured by the engine."}
              </p>
            </div>
          )}

          {/* Common fields: Confidence & Commit Message */}
          <div className="space-y-1 pt-1 border-t border-[var(--border-subtle)]">
            <div className="flex justify-between text-[10px] text-[var(--text-secondary)] uppercase tracking-wider">
              <span>Adjusted Confidence</span>
              <span className="font-mono text-[var(--accent)]">
                {confidenceIsValid ? `${(parsedConfidence * 100).toFixed(0)}%` : "unchanged"}
              </span>
            </div>
            <input
              type="range"
              min="0.1"
              max="1.0"
              step="0.05"
              aria-label="Adjusted confidence"
              value={confidenceIsValid ? String(parsedConfidence) : conf ?? "0.5"}
              onChange={(e) => setEditedConfidence(e.target.value)}
              className="w-full accent-[var(--accent)] cursor-pointer"
            />
            <p className="text-[10px] text-[var(--text-tertiary)]">
              {conf === null
                ? "This entity has no recorded confidence. Leaving this at \"unchanged\" keeps it unrecorded - the correction will not invent a value."
                : "Leave unchanged to keep the recorded value."}
            </p>
          </div>

          <div className="space-y-1">
            <label className="text-[10px] text-[var(--text-secondary)] uppercase tracking-wider">Reason for the change</label>
            <input
              type="text"
              aria-label="Reason for the change"
              value={commitMessage}
              onChange={(e) => setCommitMessage(e.target.value)}
              placeholder="e.g. Correct boundary wall assignment and connectivity"
              className="w-full h-7 px-2 rounded bg-[var(--bg-surface)] border border-[var(--border)] text-xs text-[var(--text-primary)] placeholder:text-[var(--text-tertiary)] focus:border-[var(--accent)] focus:outline-none font-mono"
            />
          </div>

          {isHistoricalVersion && (
            <div className="rounded border border-[var(--warning)]/40 bg-[var(--warning-subtle)] px-2.5 py-1.5 text-[11px] text-[var(--warning)]">
              Viewing a historical version (read-only). Return to the current version to save corrections.
            </div>
          )}

          <CorrectionActions
            world={world}
            worldId={worldId}
            activeVersion={activeVersion}
            entity={entity}
            isHistoricalVersion={isHistoricalVersion}
            commitMessage={commitMessage}
            submitting={submitting}
            setSubmitting={setSubmitting}
            setCommitError={setCommitError}
            setCommitIsStale={setCommitIsStale}
            setCommittedVersionResult={setCommittedVersionResult}
            setCommittedSuccess={setCommittedSuccess}
            selectedHostWallId={selectedHostWallId}
            setSelectedHostWallId={setSelectedHostWallId}
            pendingSplitAxis={pendingSplitAxis}
            setPendingSplitAxis={setPendingSplitAxis}
            setIsEditing={setIsEditing}
            onSelectEntity={onSelectEntity}
            onCommitCorrection={onCommitCorrection}
            onVersionMutated={onVersionMutated}
          />

          <div className="flex items-center gap-2 pt-1">
            <button
              type="button"
              onClick={handleTogglePreview}
              className={`flex-1 py-1.5 rounded font-medium text-xs flex items-center justify-center gap-1.5 transition-colors cursor-pointer border ${
                isPreviewing
                  ? "bg-[var(--warning)]/20 text-[var(--warning)] border-[var(--warning)]/40"
                  : "bg-[var(--bg-elevated)] hover:bg-[var(--bg-hover)] text-[var(--text-primary)] border-[var(--border)]"
              }`}
            >
              <Eye className="w-3.5 h-3.5" />
              <span>{isPreviewing ? "Revert 3D" : "3D Preview"}</span>
            </button>

            <button
              type="button"
              disabled={submitting}
              onClick={() => handleSaveCorrection()}
              className={`flex-1 py-1.5 rounded font-medium text-xs flex items-center justify-center gap-1.5 transition-colors cursor-pointer ${
                committedSuccess
                  ? "bg-[var(--success)] text-[var(--bg-base)]"
                  : "bg-[var(--primary)] hover:bg-[var(--primary-hover)] text-on-primary"
              }`}
            >
              {submitting ? (
                <span>Saving...</span>
              ) : committedSuccess ? (
                <>
                  <Check className="w-3.5 h-3.5" />
                  <span>Saved</span>
                </>
              ) : (
                <span>Save correction</span>
              )}
            </button>
          </div>
        </div>
      )}
    </>
  );
}
