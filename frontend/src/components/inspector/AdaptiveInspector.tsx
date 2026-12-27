"use client";

import { useState, useEffect, useMemo } from "react";
import { useStudioStore } from "@/lib/workspace/studio-store";
import { positionOf } from "@/lib/inspector/pose";
import { fetchEntityProvenance, type EntityProvenance } from "@/lib/api/provenance";
import { extractAsset, type ExtractedAssetDto } from "@/lib/api/worlds";
import {
  Armchair,
  BrickWall,
  ChevronRight,
  DoorOpen,
  Edit3,
  AppWindow,
  House,
  Layers,
  Square,
  X,
  Box,
} from "lucide-react";
import type { CamerasPayload, Entity, Geometry, WorldIR } from "@/types/worldir";
import EvidenceBadge from "@/components/ui/EvidenceBadge";
import {
  buildEntityEvidence, hasConflictingHypotheses,
} from "@/lib/viewport/inspector-evidence-model";
import { buildConfidenceFacets, readConfidence } from "@/lib/inspector/confidence-model";
import {
  allDimensionRows,
  displayName,
  entityKind,
  fmtValue,
  geometryUnitContext,
  kindLabel,
  materialSwatches,
  primaryDimensionRows,
  roomFacts,
  stateWord,
  type EntityKind,
  type Fact,
  CORRECTABLE_DIMENSION_KEYS,
} from "@/lib/inspector/entity-facts";
import { WorldFindSearchBar } from "./WorldFindSearchBar";
import { CorrectionForm } from "./CorrectionForm";
import { MultiSelectionPanel } from "./MultiSelectionPanel";
import { WorldOverview } from "./WorldOverview";
import { PropertiesTab } from "./tabs/PropertiesTab";
import { EvidenceTab } from "./tabs/EvidenceTab";
import { IssuesTab } from "./tabs/IssuesTab";
import { MeasurementsTab } from "./tabs/MeasurementsTab";
import { linkedItems } from "./linked-items";

interface AdaptiveInspectorProps {
  world: WorldIR | null;
  cameras?: CamerasPayload | null;
  worldId?: string;
  activeVersion?: string;
  selectedEntityId: string | null;
  selectedEntityIds?: string[];
  onSelectEntity: (id: string | null) => void;
  onSelectEntities?: (ids: string[]) => void;
  onFrameEntity: (id: string) => void;
  onTraceEvidence?: (evidenceId: string) => void;
  onCommitCorrection?: (
    entityId: string,
    changes: Record<string, unknown>,
    commitMessage: string
  ) => Promise<{ version_id: string; parent_version_id?: string; world_id?: string } | void>;
  onVersionMutated?: () => void;
  isHistoricalVersion?: boolean;
  onOpenDiff?: (base?: string, head?: string) => void;
  onOpenRoomConstruction?: () => void;
  onExport?: (format: "worldir" | "ply" | "cameras" | "report") => void;
  /** Set when `world` is null because the WorldIR fetch failed (e.g. a 404
   * racing a just-succeeded reconstruction), not because none was ever
   * compiled -- these must not render the same "not compiled yet" message,
   * or a real reconstruction success looks silently erased. */
  loadError?: string | null;
  onRetryLoad?: () => void;
}

type InspectorTab = "properties" | "evidence" | "measurements" | "issues";
const TABS: ReadonlyArray<{ id: InspectorTab; label: string }> = [
  { id: "properties", label: "Properties" },
  { id: "evidence", label: "Evidence" },
  { id: "measurements", label: "Measurements" },
  { id: "issues", label: "Issues" },
];

const KIND_ICON: Record<EntityKind, typeof Box> = {
  room: House, wall: BrickWall, window: AppWindow, door: DoorOpen, floor: Layers, ceiling: Square, furniture: Armchair, other: Box,
};

export default function AdaptiveInspector({
  world,
  cameras = null,
  worldId = "current-world",
  activeVersion,
  selectedEntityId,
  selectedEntityIds,
  onSelectEntity,
  onSelectEntities,
  onFrameEntity,
  onTraceEvidence,
  onCommitCorrection,
  onVersionMutated,
  isHistoricalVersion = false,
  onOpenDiff,
  onOpenRoomConstruction,
  onExport,
  loadError,
  onRetryLoad,
}: AdaptiveInspectorProps) {
  const [tab, setTab] = useState<InspectorTab>("properties");
  const [isEditing, setIsEditing] = useState(false);
  const [previewImageId, setPreviewImageId] = useState<string | null>(null);
  // Edit actions exist only in the Studio's Edit mode.
  const canEdit = useStudioStore((s) => s.mode === "edit");
  if (!canEdit && isEditing) setIsEditing(false);

  const entity: Entity | null =
    world && selectedEntityId && world.entities
      ? world.entities[selectedEntityId] ?? null
      : null;

  const geometry: Geometry | null =
    world && entity && entity.geometry_ids && entity.geometry_ids.length > 0 && world.geometries
      ? world.geometries[entity.geometry_ids[0]] ?? null
      : null;

  return (
    <aside
      aria-label="Properties"
      className="w-full h-full flex flex-col overflow-hidden bg-[var(--bg-surface)] text-[var(--text-primary)]"
    >
      <div className="p-2.5 border-b border-[var(--border-subtle)] bg-[var(--bg-surface)]">
        <WorldFindSearchBar
          worldId={worldId}
          version={activeVersion}
          onSelectEntity={(id) => onSelectEntity(id)}
          onFrameEntity={onFrameEntity}
        />
      </div>
      {selectedEntityIds && selectedEntityIds.length > 1 && world ? (
        <MultiSelectionPanel
          world={world}
          worldId={worldId}
          activeVersion={activeVersion}
          selectedEntityIds={selectedEntityIds}
          isHistoricalVersion={isHistoricalVersion}
          canEdit={canEdit}
          onSelectEntity={onSelectEntity}
          onSelectEntities={onSelectEntities}
          onVersionMutated={onVersionMutated}
        />
      ) : entity ? (
        <EntityDetails
          key={entity.id}
          world={world}
          cameras={cameras}
          worldId={worldId}
          activeVersion={activeVersion}
          entity={entity}
          geometry={geometry}
          tab={tab}
          setTab={setTab}
          onSelectEntity={onSelectEntity}
          onFrame={() => onFrameEntity(entity.id)}
          onFrameEntity={onFrameEntity}
          onTraceEvidence={onTraceEvidence}
          onCommitCorrection={onCommitCorrection}
          onVersionMutated={onVersionMutated}
          isHistoricalVersion={isHistoricalVersion}
          onOpenDiff={onOpenDiff}
          canEdit={canEdit}
          isEditing={isEditing}
          setIsEditing={setIsEditing}
          previewImageId={previewImageId}
          setPreviewImageId={setPreviewImageId}
        />
      ) : (
        <WorldOverview
          world={world}
          worldId={worldId}
          activeVersion={activeVersion}
          onOpenRoomConstruction={canEdit ? onOpenRoomConstruction : undefined}
          onExport={onExport}
          loadError={loadError}
          onRetryLoad={onRetryLoad}
        />
      )}
    </aside>
  );
}

function EntityDetails({
  world,
  cameras,
  worldId,
  activeVersion,
  entity,
  geometry,
  tab,
  setTab,
  onSelectEntity,
  onFrame,
  onFrameEntity,
  onTraceEvidence,
  onCommitCorrection,
  onVersionMutated,
  isHistoricalVersion = false,
  onOpenDiff,
  canEdit,
  isEditing,
  setIsEditing,
  previewImageId,
  setPreviewImageId,
}: {
  world: WorldIR | null;
  cameras?: CamerasPayload | null;
  worldId: string;
  activeVersion?: string;
  entity: Entity;
  geometry: Geometry | null;
  tab: InspectorTab;
  setTab: (t: InspectorTab) => void;
  onSelectEntity: (id: string | null) => void;
  onFrame: () => void;
  onFrameEntity?: (id: string) => void;
  onTraceEvidence?: (evidenceId: string) => void;
  onCommitCorrection?: (
    entityId: string,
    changes: Record<string, unknown>,
    commitMessage: string
  ) => Promise<{ version_id: string; parent_version_id?: string; world_id?: string } | void>;
  onVersionMutated?: () => void;
  isHistoricalVersion?: boolean;
  onOpenDiff?: (base?: string, head?: string) => void;
  canEdit: boolean;
  isEditing: boolean;
  setIsEditing: (v: boolean) => void;
  previewImageId: string | null;
  setPreviewImageId: (id: string | null) => void;
}) {
  // Confidence is a measurement the compiler makes, or it is absent. It is
  // never defaulted: a fabricated 0.5 was rendered as "50.0%" and, worse,
  // was sent on every correction commit -- writing an invented number into
  // WorldIR and the new WorldStore version.
  const conf: number | null =
    typeof entity.confidence === "number" && Number.isFinite(entity.confidence)
      ? entity.confidence
      : null;

  const [lastEntityId, setLastEntityId] = useState(entity.id);
  const [extracting, setExtracting] = useState(false);
  const [extractedAsset, setExtractedAsset] = useState<ExtractedAssetDto | null>(null);
  const [extractError, setExtractError] = useState<string | null>(null);

  if (lastEntityId !== entity.id) {
    setLastEntityId(entity.id);
    setExtractedAsset(null);
    setExtractError(null);
  }

  const handleExtractAsset = async () => {
    setExtracting(true);
    setExtractError(null);
    try {
      const res = await extractAsset(worldId, entity.id, entity.name || undefined);
      setExtractedAsset(res);
    } catch (err: unknown) {
      setExtractError(err instanceof Error ? err.message : "Failed to extract asset");
    } finally {
      setExtracting(false);
    }
  };

  const pos = positionOf(entity.transform);
  const observations = entity.observations || [];

  // F6: a typed real dimension is VERIFIED evidence, carried across rebuilds by the server.
  const dimensionEntries = Object.entries(
    ((entity.custom_properties?.dimensions as Record<string, { value?: number; unit?: string; state?: string }>) || {})
  ).filter(([k, v]) => CORRECTABLE_DIMENSION_KEYS.has(k) && v && typeof v.value === "number");
  const [dimensionProp, setDimensionProp] = useState<string>(dimensionEntries[0]?.[0] ?? "");
  const [isPreviewing, setIsPreviewing] = useState(false);
  if (!canEdit && isPreviewing) setIsPreviewing(false);
  // Leaving Edit drops an unsaved preview from the 3D view.
  useEffect(() => {
    if (!canEdit) window.dispatchEvent(new CustomEvent("clear-correction-preview"));
  }, [canEdit]);

  const childrenList = useMemo<Entity[]>(() => {
    if (!world?.entities) return [];
    return Object.values(world.entities).filter(
      (e) =>
        e.parent_id === entity.id ||
        (entity.relationships || []).some(
          (r) =>
            (r.type === "contains" || (r as { kind?: string }).kind === "contains") &&
            (r.target_id === e.id || (r as { target_entity_id?: string }).target_entity_id === e.id)
        )
    );
  }, [world, entity]);

  const parentEntity = useMemo(() => {
    if (!entity.parent_id || !world?.entities) return null;
    return world.entities[entity.parent_id] || null;
  }, [entity.parent_id, world]);

  // Real, entity-specific trace-to-evidence -- refetched whenever the
  // selected entity (or world) changes.
  const [provenance, setProvenance] = useState<EntityProvenance | null | undefined>(undefined);
  // A failed load is not "no photographs": only a 404 (null) means there is nothing to trace.
  const [provenanceFailed, setProvenanceFailed] = useState(false);
  useEffect(() => {
    let cancelled = false;
    fetchEntityProvenance(worldId, entity.id).then(
      (p) => {
        if (!cancelled) setProvenance(p);
      },
      () => {
        if (cancelled) return;
        setProvenance(null);
        setProvenanceFailed(true);
      },
    );
    return () => {
      cancelled = true;
    };
  }, [worldId, entity.id]);
  const provenanceLoading = provenance === undefined;

  const geomUnits = geometryUnitContext(geometry, world);
  const extentDimensions = geometry?.bounds_min && geometry?.bounds_max ? {
    x: Math.abs(geometry.bounds_max.x - geometry.bounds_min.x),
    y: Math.abs(geometry.bounds_max.y - geometry.bounds_min.y),
    z: Math.abs(geometry.bounds_max.z - geometry.bounds_min.z),
    volume:
      Math.abs(geometry.bounds_max.x - geometry.bounds_min.x) *
      Math.abs(geometry.bounds_max.y - geometry.bounds_min.y) *
      Math.abs(geometry.bounds_max.z - geometry.bounds_min.z),
  } : null;

  const evidence = useMemo(() => buildEntityEvidence(entity), [entity]);

  const entities = (world?.entities ?? {}) as Record<string, Entity>;
  const kind = entityKind(entity);
  const title = displayName(entity);
  const KindIcon = KIND_ICON[kind];
  const subtype = typeof entity.custom_properties?.subtype === "string" ? (entity.custom_properties.subtype as string) : null;
  const subtitle = subtype ? `${kindLabel(entity)} · ${subtype}` : kindLabel(entity);

  const facets = useMemo(() => buildConfidenceFacets(entity, entities), [entity, world]); // eslint-disable-line react-hooks/exhaustive-deps
  const dimRows = useMemo(() => primaryDimensionRows(entity, evidence.dimensions), [entity, evidence.dimensions]);
  const allRows = useMemo(() => allDimensionRows(entity, evidence.dimensions), [entity, evidence.dimensions]);
  const swatches = useMemo(() => materialSwatches(entity), [entity]);
  const materialReading = readConfidence(entity.custom_properties?.material_confidence);
  const photos = (provenance?.evidence ?? []).filter((ev) => ev.evidence_type === "photo");

  const stateSuffix = (s: Parameters<typeof stateWord>[0]) => (s === "MEASURED" || s === "VERIFIED" || s === null ? "" : ` (${stateWord(s).toLowerCase()})`);
  const rowFacts: Fact[] = dimRows.map((r) => ({
    label: r.assumedDefault ? `${r.label} (assumed default)` : `${r.label}${stateSuffix(r.state)}`,
    value: fmtValue(r.value, r.unit),
  }));
  const parentLevel = entity.parent_id ? entities[entity.parent_id] : undefined;
  const levelName = parentLevel && (parentLevel.type === "storey" || parentLevel.type === "level") ? displayName(parentLevel) : null;
  const overviewFacts: Fact[] = kind === "room" ? roomFacts(entity, evidence.dimensions, levelName) : rowFacts;
  const mainSize = kind === "room" ? overviewFacts.find((f) => f.label.startsWith("Area")) : overviewFacts[0];
  const photoCount = provenanceLoading
    ? "Photos: …"
    : provenanceFailed
      ? "Photos: unknown"
      : `${photos.length} ${provenance?.trace_level === "session" ? "session " : ""}photo${photos.length === 1 ? "" : "s"}`;

  const shownLinked = linkedItems(entity, entities, kind, parentEntity, childrenList);

  const focusEntity = (id: string) => {
    onSelectEntity(id);
    onFrameEntity?.(id);
  };

  const toggleEditing = () => {
    if (isEditing && isPreviewing) {
      window.dispatchEvent(new CustomEvent("clear-correction-preview"));
      setIsPreviewing(false);
    }
    setIsEditing(!isEditing);
  };
  const correctDimension = (key: string) => {
    if (dimensionEntries.some(([k]) => k === key)) setDimensionProp(key);
    setIsEditing(true);
    requestAnimationFrame(() => document.querySelector('[data-testid="verified-dimension"]')?.scrollIntoView({ block: "nearest" }));
  };

  const iconBtn =
    "p-1.5 rounded text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-hover)] transition-colors cursor-pointer";

  return (
    <>
      <header className="shrink-0 border-b border-[var(--border)] bg-[var(--bg-surface)] px-4 pt-3">
        <div className="flex items-center gap-3">
          <span aria-hidden className="grid h-10 w-10 shrink-0 place-items-center rounded-md bg-[var(--accent-subtle)] text-[var(--accent)]">
            <KindIcon className="h-5 w-5" />
          </span>
          <div className="min-w-0 flex-1">
            <div className="flex items-center gap-1.5 min-w-0">
              <h2 className="truncate text-[15px] font-semibold leading-tight text-[var(--text-primary)]" title={title}>{title}</h2>
              <EvidenceBadge provenance={entity.provenance} hasConflict={hasConflictingHypotheses(evidence)} className="text-[9px]" />
            </div>
            <p className="truncate text-[12px] text-[var(--text-secondary)]">{subtitle}</p>
            <p className="flex items-center gap-2 text-[11px] text-[var(--text-secondary)]">
              <span className="truncate font-mono-num" data-testid="inspector-main-size">
                {mainSize ? `${mainSize.label} ${mainSize.value}` : "Size not recorded"}
              </span>
              <button
                type="button"
                data-testid="inspector-photo-count"
                onClick={() => setTab("evidence")}
                title="Show the evidence"
                className="shrink-0 cursor-pointer text-[var(--accent)] hover:underline"
              >
                {photoCount}
              </button>
            </p>
          </div>
          {canEdit && (
            <button
              type="button"
              disabled={isHistoricalVersion}
              onClick={toggleEditing}
              aria-pressed={isEditing}
              title={
                isHistoricalVersion
                  ? "Read-only: return to the current version to edit"
                  : isEditing
                    ? "Close the correction form"
                    : "Correct this item"
              }
              aria-label="Correct this item"
              className={`${iconBtn} disabled:opacity-35 disabled:cursor-not-allowed ${isEditing ? "bg-[var(--accent-subtle)] text-[var(--accent)]" : ""}`}
            >
              <Edit3 className="h-4 w-4" />
            </button>
          )}
          <button
            type="button"
            onClick={() => {
              setIsEditing(false);
              onSelectEntity(null);
            }}
            title="Deselect [Esc]"
            aria-label="Deselect"
            className={iconBtn}
          >
            <X className="h-4 w-4" />
          </button>
          <button type="button" onClick={onFrame} title="Show in 3D view [F]" aria-label="Show in 3D view" className={iconBtn}>
            <ChevronRight className="h-4 w-4" />
          </button>
        </div>
        <div
          role="tablist"
          aria-label="Item properties"
          className="mt-3 flex gap-4"
          onKeyDown={(e) => {
            const i = TABS.findIndex((t) => t.id === tab);
            const n = e.key === "ArrowRight" ? i + 1 : e.key === "ArrowLeft" ? i - 1 : e.key === "Home" ? 0 : e.key === "End" ? TABS.length - 1 : null;
            if (n === null) return;
            e.preventDefault();
            e.stopPropagation();
            const next = TABS[(n + TABS.length) % TABS.length].id;
            setTab(next);
            document.getElementById(`insp-tab-${next}`)?.focus();
          }}
        >
          {TABS.map((t) => (
            <button
              key={t.id}
              id={`insp-tab-${t.id}`}
              role="tab"
              type="button"
              aria-selected={tab === t.id}
              aria-controls="insp-panel"
              tabIndex={tab === t.id ? 0 : -1}
              onClick={() => setTab(t.id)}
              className={`-mb-px border-b-2 pb-2 text-[12px] transition-colors cursor-pointer ${
                tab === t.id
                  ? "border-[var(--accent)] font-medium text-[var(--text-primary)]"
                  : "border-transparent text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
              }`}
            >
              {t.label}
            </button>
          ))}
        </div>
      </header>

      <div id="insp-panel" role="tabpanel" aria-labelledby={`insp-tab-${tab}`} className="min-h-0 flex-1 space-y-5 overflow-y-auto px-4 py-4 text-xs">
        <CorrectionForm
          world={world}
          worldId={worldId}
          activeVersion={activeVersion}
          entity={entity}
          conf={conf}
          pos={pos}
          onSelectEntity={onSelectEntity}
          onCommitCorrection={onCommitCorrection}
          onVersionMutated={onVersionMutated}
          isHistoricalVersion={isHistoricalVersion}
          onOpenDiff={onOpenDiff}
          isEditing={isEditing}
          setIsEditing={setIsEditing}
          isPreviewing={isPreviewing}
          setIsPreviewing={setIsPreviewing}
          dimensionEntries={dimensionEntries}
          dimensionProp={dimensionProp}
          setDimensionProp={setDimensionProp}
        />
        {tab === "measurements" && (
          <MeasurementsTab
            world={world}
            entity={entity}
            geometry={geometry}
            dimRows={dimRows}
            allRows={allRows}
            extentDimensions={extentDimensions}
            geomUnits={geomUnits}
            onCorrect={canEdit && onCommitCorrection ? correctDimension : undefined}
          />
        )}
        {tab === "issues" && <IssuesTab entity={entity} kind={kind} conf={conf} hypotheses={evidence.hypotheses} />}
        {tab === "evidence" && (
          <EvidenceTab
            world={world}
            cameras={cameras}
            worldId={worldId}
            entity={entity}
            title={title}
            evidence={evidence}
            facets={facets}
            observations={observations}
            provenance={provenance}
            provenanceFailed={provenanceFailed}
            previewImageId={previewImageId}
            setPreviewImageId={setPreviewImageId}
            onTraceEvidence={onTraceEvidence}
          />
        )}
        {tab === "properties" && (
          <PropertiesTab
            world={world}
            worldId={worldId}
            version={activeVersion}
            entity={entity}
            entities={entities}
            photo={photos[0]}
            overviewFacts={overviewFacts}
            linked={shownLinked}
            swatches={swatches}
            materialReading={materialReading}
            parentEntity={parentEntity}
            childrenList={childrenList}
            versionLabel={provenanceLoading ? "…" : provenance?.version_id || activeVersion || (provenanceFailed ? "Unknown" : "Not compiled")}
            position={pos ? `${pos.x.toFixed(2)}, ${pos.y.toFixed(2)}, ${pos.z.toFixed(2)}` : "Unavailable"}
            volume={extentDimensions ? `${extentDimensions.volume.toFixed(2)} ${geomUnits.volumeLabel}` : "Unavailable"}
            asset={{ extracting, extractedAsset, extractError, onExtract: handleExtractAsset }}
            onFocusEntity={focusEntity}
            onSelectEntity={onSelectEntity}
            onCommitCorrection={canEdit ? onCommitCorrection : undefined}
          />
        )}
      </div>
    </>
  );
}
