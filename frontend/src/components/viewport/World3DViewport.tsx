"use client";

/**
 * World3DViewport: the dark architectural-studio 3D viewport (mode tabs above, tool column right, toolbar bottom).
 *
 * Props (all optional ones are backwards compatible; omit them and the viewport manages that state itself):
 *  - mode / onModeChange: "realistic" | "wireframe" | "confidence". Controlled when `mode` is given, otherwise the
 *    choice is internal and remembered in localStorage (failures ignored).
 *  - cutaway / onCutawayChange: dollhouse cutaway (ceiling + camera-facing walls hidden). Default ON. A selected
 *    entity is always revealed, so choosing a cut-away wall from the hierarchy shows it.
 *  - hiddenEntityIds: Set<string> of entity ids to hide (shell parts and bounding boxes), e.g. hierarchy eye toggles.
 *  - onSelectEntity / selectedEntityId / queryMatchingIds / onMeasurementChange / worldId: unchanged.
 */

import { useEffect, useMemo, useRef, useState, useCallback } from "react";
import { Euler, Quaternion } from "three";
import {
  Maximize2,
  Eye,
  Camera,
  Box,
  AlertTriangle,
  Sparkles,
  Ruler,
  Grid,
  X,
  Layers,
  Workflow,
  MousePointer2,
  Hand,
  Orbit,
  ZoomIn,
  ZoomOut,
  Crosshair,
  Scissors,
  FileText,
  Download,
  MoveHorizontal,
  Compass,
  History,
  Globe,
  Cpu,
  Footprints,
  ShieldAlert,
  Network,
  Users,
  Calculator,
  ShieldCheck,
  Flame,
  RotateCcw,
} from "lucide-react";
import {
  WorldSceneController,
  type ViewportLayers,
  type ViewPreset,
  type MeasurementResult,
  type ViewportStatistics,
  type PointerTool,
  type CameraInfo,
} from "@/lib/viewport/three-scene";
import type {
  CamerasPayload,
  WorldIR,
} from "@/types/worldir";
import { legendFor } from "@/lib/viewport/room-shell-model";
import { furnitureRecord } from "@/lib/viewport/furniture-appearance";
import { sameView, type FocusLink, type ViewFocus } from "@/lib/viewport/linked-camera";
import { getWorldHistory } from "@/lib/viewport/history-stack";
import { focusFromPose, poseFromFocus } from "@/lib/viewport/split-model";
import { outdoorSummary } from "@/lib/viewport/outdoor-model";
import {
  VIEW_MODES,
  axisGizmo,
  formatMeters,
  loadStoredMode,
  niceScale,
  storeMode,
  viewModeToRender,
  type ViewMode,
} from "@/lib/viewport/view-model";
import { resolveUnitContext } from "@/lib/viewport/measure-model";
import { DEFAULT_POINT_SIZE, MAX_POINT_SIZE, MIN_POINT_SIZE, type PointColorMode } from "@/lib/viewport/point-cloud-model";
import type { ClippingAxis, ClippingState } from "@/lib/viewport/clipping-model";
import { captureTitle, isUnplaced, STRUCTURE_COLORS, type CaptureQuality, type StructurePoint } from "@/lib/viewport/structure-points-model";
import MeasurementPanel from "./MeasurementPanel";
import WalkthroughHUD from "./WalkthroughHUD";
import MiniMapOverlay from "./MiniMapOverlay";
import SplatControlsOverlay from "@/components/studio/SplatControlsOverlay";
import {
  fetchSplatMetadata,
  fetchSplatBuffer,
  generateWorldSplats,
  uploadWorldSplats,
  type SplatMetadata,
} from "@/lib/api/splats";
import { formatSplatCount, type HybridRenderMode } from "@/lib/viewport/splat-model";
import {
  fetchWorldNavigation,
  createWorldBookmark,
  type NavigationData,
  type SpatialBookmark,
} from "@/lib/api/navigation";
import {
  interpolateTourPose,
  detectActiveRoom,
} from "@/lib/viewport/tour-model";
import TransformGizmoToolbar from "@/components/studio/TransformGizmoToolbar";
import { CapturePlanPanel } from "@/components/studio/CapturePlanPanel";
import type { CapturePlanSummary } from "@/lib/studio/capture-plan-model";
import { StoreySelector } from "@/components/studio/StoreySelector";
import type { StoreyLevelItem } from "@/lib/studio/storey-model";
import { TemporalDiffSlider } from "@/components/studio/TemporalDiffSlider";
import { SpatialIntelligencePanel } from "@/components/studio/SpatialIntelligencePanel";
import { TechnologiesPanel } from "@/components/studio/TechnologiesPanel";
import type { SpatialIntelligenceSummary } from "@/lib/studio/spatial-intelligence-model";
import type {
  TemporalDiffSummary,
  TemporalEpochSummary,
} from "@/lib/studio/temporal-model";
import {
  fetchWorldEpochs,
  fetchTemporalCompare,
} from "@/lib/api/temporal";

import type { ClashItem, ClashReportSummary } from "@/lib/studio/clash-bcf-model";
import { fetchWorldClashes, downloadBcfZip } from "@/lib/api/bcf";
// Specialist tools load when first opened, not with the Studio (RE-PERF-000016).
import AnalyzeDrawer, { SectionDrawingModal, TakeoffScheduleModal, ClashDetectionPanel, LifeSafetyAccessibilityModal, ThermalEnvelopeModal, SurfaceQualityPanel, MepTopologyPanel } from "@/components/studio/AnalyzeDrawer";
import { useStudioStore, type DrawerTool } from "@/lib/workspace/studio-store";
import StateBlock from "@/components/ui/StateBlock";
import { CollabPresenceBar } from "@/components/studio/CollabPresenceBar";
import { SpatialMarkupModal } from "@/components/studio/SpatialMarkupModal";
import type { PeerPresence, SpatialMarkup, MarkupTrade, MarkupStatus } from "@/lib/studio/collab-presence-model";
import {
  sendCollabHeartbeat,
  fetchCollabMarkups,
  createSpatialMarkup,
  deleteSpatialMarkup,
} from "@/lib/api/collab";
import type { MepFacilityTopology, MepSegment } from "@/lib/studio/mep-topology-model";
import {
  fetchMepTopology,
  detectMepTopology,
} from "@/lib/api/mep";
import type {
  HeatmapData,
  SurfaceQualityReport,
} from "@/lib/studio/surface-quality-model";
import {
  fetchSurfaceQuality,
  fetchSurfaceHeatmap,
  downloadSurfaceCertificatePdf,
} from "@/lib/api/surface-quality";


import { DEFAULT_SNAP_CONFIG, type TransformGizmoMode, type SnapConfig } from "@/lib/studio/transform-types";

const NO_SHELL_REASON =
  "Nothing to draw yet, so the view modes are unavailable.";

const PANEL = { background: "var(--bg-surface)", border: "1px solid var(--border)" } as const;

interface World3DViewportProps {
  /** An immutable historical version is on screen: no transform gizmo. */
  isHistoricalVersion?: boolean;
  /** Commits a gizmo drag through the WorldStore; a rejection rolls the mesh back and shows the reason. */
  onCommitTransform?: (
    entityId: string,
    transform: { position: { x: number; y: number; z: number }; rotation: { w: number; x: number; y: number; z: number } },
  ) => Promise<unknown>;
  /** share this camera's view with the other panes of a split view */
  focusLink?: FocusLink;
  /** Engineer overlays (stats, layer toggles, compass, empty/failed explanations). Default on; Simple mode turns it off. */
  chrome?: boolean;
  /** Layer visibility the scene starts with (merged over the defaults). */
  initialLayers?: Partial<ViewportLayers> | null;
  /** Entity id -> quality band. When set, entities are coloured by band instead of by type. */
  bandOverlay?: Record<string, string> | boolean | null;
  /** Increment to frame the whole model. */
  frameSignal?: number;
  world: WorldIR | null;
  points: Float32Array | null;
  cameras: CamerasPayload | null;
  mesh?: { positions: Float32Array; indices: Uint32Array } | null;
  /** Room corners / opening corners / dimension points (the cloud's frame). Shown instead of the dense cloud unless "Full point cloud" is on. */
  structurePoints?: StructurePoint[] | null;
  /** Capture-quality verdict. When "insufficient" the photos were not placed in one 3D space: no room is drawn, an explanation is shown. */
  captureQuality?: CaptureQuality | null;
  selectedEntityId: string | null;
  onSelectEntity: (id: string | null) => void;
  selectedEntityIds?: string[];
  onSelectEntities?: (ids: string[]) => void;
  highlightedEvidenceId?: string | null;
  onSelectEvidence?: (id: string | null) => void;
  queryMatchingIds?: Set<string> | null;
  isLoading?: boolean;
  loadingMessage?: string;
  hasNoWorldData?: boolean;
  /** why the world could not be fetched: a failed load is not an empty world */
  loadFailure?: string | null;
  onRetryLoad?: () => void;
  onMeasurementChange?: (measurement: MeasurementResult | null) => void;
  onOpenRoomConstruction?: () => void;
  /** Needed to save/list measurements; without it measuring still works but cannot persist. */
  worldId?: string | null;
  mode?: ViewMode;
  onModeChange?: (mode: ViewMode) => void;
  hiddenEntityIds?: Set<string>;
  cutaway?: boolean;
  onCutawayChange?: (on: boolean) => void;
  /** Next-best-view capture plan recommendations. */
  capturePlan?: CapturePlanSummary | null;
  onSelectCaptureViewpoint?: (viewpointId: string) => void;
  /** Multi-storey building vertical levels. */
  storeys?: StoreyLevelItem[] | null;
  activeStoreyId?: string | "all";
  onSelectStorey?: (storeyId: string | "all") => void;
  /** Multi-epoch temporal diff between baseline and current state. */
  temporalDiff?: TemporalDiffSummary | null;
  onSelectTemporalEntity?: (entityId: string) => void;
  /** Spatial intelligence summary (georeference, building envelope, architectural style, physics, lighting). */
  spatialIntelligence?: SpatialIntelligenceSummary | null;
}

function IconButton({
  label, active = false, disabled = false, onClick, children, "data-testid": testId,
}: { label: string; active?: boolean; disabled?: boolean; onClick: () => void; children: React.ReactNode; "data-testid"?: string }) {
  return (
    <button
      type="button"
      title={label}
      aria-label={label}
      aria-pressed={active}
      disabled={disabled}
      onClick={onClick}
      data-testid={testId}
      className="flex h-8 w-8 items-center justify-center rounded transition-colors disabled:cursor-not-allowed disabled:opacity-35 cursor-pointer"
      style={{
        color: active ? "var(--accent)" : "var(--text-secondary)",
        background: active ? "var(--accent-subtle)" : "transparent",
      }}
    >
      {children}
    </button>
  );
}

export default function World3DViewport({
  world,
  points,
  cameras,
  mesh = null,
  structurePoints = null,
  captureQuality = null,
  selectedEntityId,
  onSelectEntity,
  selectedEntityIds,
  onSelectEntities,
  highlightedEvidenceId,
  onSelectEvidence,
  queryMatchingIds = null,
  isLoading = false,
  loadingMessage = "Initializing 3D spatial viewport...",
  hasNoWorldData = false,
  loadFailure = null,
  onRetryLoad,
  onMeasurementChange,
  onOpenRoomConstruction,
  worldId,
  mode: modeProp,
  onModeChange,
  hiddenEntityIds,
  cutaway: cutawayProp,
  onCutawayChange,
  capturePlan: capturePlanProp,
  onSelectCaptureViewpoint: onSelectCaptureViewpointProp,
  storeys: storeysProp,
  activeStoreyId: activeStoreyIdProp,
  onSelectStorey: onSelectStoreyProp,
  temporalDiff: temporalDiffProp,
  onSelectTemporalEntity: onSelectTemporalEntityProp,
  spatialIntelligence: spatialIntelligenceProp,
  chrome = true,
  initialLayers = null,
  bandOverlay = null,
  frameSignal = 0,
  focusLink,
  isHistoricalVersion = false,
  onCommitTransform,
}: World3DViewportProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const controllerRef = useRef<WorldSceneController | null>(null);
  const getController = useCallback(() => controllerRef.current, []);
  // Latest callbacks, so the controller is created once and never torn down by an unstable parent callback.
  const onSelectRef = useRef(onSelectEntity);
  const onSelectEntitiesRef = useRef(onSelectEntities);
  const onMeasureRef = useRef(onMeasurementChange);
  useEffect(() => {
    onSelectRef.current = onSelectEntity;
    onSelectEntitiesRef.current = onSelectEntities;
    onMeasureRef.current = onMeasurementChange;
  }, [onSelectEntity, onSelectEntities, onMeasurementChange]);

  const unplaced = isUnplaced(captureQuality);
  const [layers, setLayers] = useState<ViewportLayers>({
    points: true,
    fullCloud: false,
    entities: true,
    cameras: true,
    mesh: true,
    oversized: false,
    uncertainty: false,
    walls: true,
    topology: true,
    shell: true,
    bounds: false,
    ...(initialLayers ?? {}),
  });
  const [modeState, setModeState] = useState<ViewMode>(() => (typeof window !== "undefined" ? loadStoredMode() : "realistic"));
  const mode = modeProp ?? modeState;
  const [cutawayState, setCutawayState] = useState(true);
  const cutaway = cutawayProp ?? cutawayState;
  const [hasShell, setHasShell] = useState(false);
  const [hasEntities, setHasEntities] = useState(false);
  const [outdoorInfo, setOutdoorInfo] = useState<{ summary: string; total: number; imported: number; generated: number; skipped: number } | null>(null);
  // the view modes apply to the room shell AND to map-imported / generated outdoor parts
  const hasModes = hasShell || hasEntities || outdoorInfo !== null;

  // Linked panes. The camera is read four times a second (no render loop): every way of moving it is covered.
  const hasWorld = Boolean(world);
  useEffect(() => {
    if (!focusLink || !hasWorld) return;
    let last: ViewFocus | null = null;
    let ticks = 0;
    const aspect = () => {
      const el = containerRef.current;
      return el?.clientHeight ? el.clientWidth / el.clientHeight : 1;
    };
    const apply = (focus: ViewFocus) => {
      const controller = controllerRef.current;
      if (!controller || ticks < 2) return;
      const pose = poseFromFocus(focus, controller.getCameraPose(), aspect());
      controller.flyToBookmark(pose.position, pose.target, false);
      last = focusFromPose(controller.getCameraPose(), aspect());
    };
    const leave = focusLink.join("3d", apply);
    const timer = setInterval(() => {
      const controller = controllerRef.current;
      // half a second for the first framing animation to end before the shared view takes over
      if (!controller || ++ticks < 2) return;
      if (ticks === 2 && focusLink.focus) return apply(focusLink.focus);
      const now = focusFromPose(controller.getCameraPose(), aspect());
      if (last && sameView(now, last)) return;
      last = now;
      focusLink.send("3d", now);
    }, 250);
    return () => {
      clearInterval(timer);
      leave();
    };
  }, [focusLink, hasWorld]);
  const [tool, setTool] = useState<PointerTool>("select");
  const [gizmoMode, setGizmoMode] = useState<TransformGizmoMode>("translate");
  const [snapConfig, setSnapConfig] = useState<SnapConfig>(DEFAULT_SNAP_CONFIG);

  // Multi-Room Semantic Navigation & Walkthrough Tour State (Track B)
  const [navData, setNavData] = useState<NavigationData | null>(null);
  const [isTourPlaying, setIsTourPlaying] = useState(false);
  const [tourElapsedSeconds, setTourElapsedSeconds] = useState(0);
  const [tourSpeed, setTourSpeed] = useState(1);
  const [activeRoomName, setActiveRoomName] = useState("");
  const [tourNarration, setTourNarration] = useState("");
  const [walkPlayerPos, setWalkPlayerPos] = useState<[number, number, number]>([0, 1.65, 0]);
  const [walkPlayerYaw, setWalkPlayerYaw] = useState(0);

  // Studio Intelligence state fallbacks (from props or world.metadata)
  const resolvedCapturePlan = capturePlanProp ?? ((world?.metadata as Record<string, unknown> | undefined)?.capture_plan as CapturePlanSummary | null) ?? null;
  const resolvedStoreys = storeysProp ?? ((world?.metadata as Record<string, unknown> | undefined)?.storeys as StoreyLevelItem[] | null) ?? (((world?.metadata as Record<string, unknown> | undefined)?.vertical_topology as Record<string, unknown> | undefined)?.storeys as StoreyLevelItem[] | null) ?? null;
  const resolvedTemporalDiff = temporalDiffProp ?? ((world?.metadata as Record<string, unknown> | undefined)?.temporal_diff as TemporalDiffSummary | null) ?? null;

  const [showCapturePlan, setShowCapturePlan] = useState(false);
  const [selectedCaptureViewpointId, setSelectedCaptureViewpointId] = useState<string | null>(null);
  const [showCameraCones, setShowCameraCones] = useState(true);

  const [showStoreys, setShowStoreys] = useState(false);
  const [activeStoreyIdState, setActiveStoreyIdState] = useState<string | "all">("all");
  const activeStorey = activeStoreyIdProp ?? activeStoreyIdState;
  const [isolateStorey, setIsolateStorey] = useState(false);

  const [showTemporalDiff, setShowTemporalDiff] = useState(false);
  const [temporalSplitRatio, setTemporalSplitRatio] = useState(0.5);
  const [activeTemporalDiff, setActiveTemporalDiff] = useState<TemporalDiffSummary | null>(null);
  const [availableEpochs, setAvailableEpochs] = useState<TemporalEpochSummary[]>([]);
  const [isTemporalLoading, setIsTemporalLoading] = useState(false);
  const effectiveTemporalDiff = resolvedTemporalDiff ?? activeTemporalDiff;

  const handleToggleTemporal = useCallback(async () => {
    const next = !showTemporalDiff;
    setShowTemporalDiff(next);
    if (next && !resolvedTemporalDiff && world?.id && availableEpochs.length === 0) {
      setIsTemporalLoading(true);
      try {
        const epData = await fetchWorldEpochs(world.id);
        if (epData.epochs) {
          setAvailableEpochs(epData.epochs);
          if (epData.epochs.length >= 2) {
            const cmp = await fetchTemporalCompare(world.id, {
              fromEpoch: epData.epochs[0].epoch_id,
              toEpoch: epData.epochs[epData.epochs.length - 1].epoch_id,
              includeSpatialClusters: true,
            });
            setActiveTemporalDiff(cmp);
          }
        }
      } catch (err) {
        console.warn("Failed to load epochs or temporal comparison:", err);
      } finally {
        setIsTemporalLoading(false);
      }
    }
  }, [showTemporalDiff, resolvedTemporalDiff, world, availableEpochs.length]);

  const handleSelectEpochs = useCallback(async (fromEpochId: string, toEpochId: string) => {
    if (!world?.id) return;
    setIsTemporalLoading(true);
    try {
      const cmp = await fetchTemporalCompare(world.id, {
        fromEpoch: fromEpochId,
        toEpoch: toEpochId,
        includeSpatialClusters: true,
      });
      setActiveTemporalDiff(cmp);
    } catch (err) {
      console.warn("Failed to compare epochs:", err);
    } finally {
      setIsTemporalLoading(false);
    }
  }, [world]);

  // The Analyze drawer: the studio store holds which tool is open, this component holds the tool's data.
  const drawer = useStudioStore((s) => s.drawer);
  const openDrawer = useCallback((tool: Exclude<DrawerTool, null>) => useStudioStore.getState().dispatch({ type: "openDrawer", tool }), []);
  /** Opens `tool`, or closes it when it is already open; returns whether it is now open. */
  const toggleDrawer = useCallback((tool: Exclude<DrawerTool, null>) => {
    const { drawer: current, dispatch } = useStudioStore.getState();
    dispatch(current === tool ? { type: "closeDrawer" } : { type: "openDrawer", tool });
    return current !== tool;
  }, []);
  // Leaving the 3D view drops these tools' data, so their drawer closes with it. The microtask skips React's
  // development-mode unmount-and-remount, which would otherwise close a drawer opened by ?panel=.
  const stillHere = useRef(false);
  useEffect(() => {
    stillHere.current = true;
    return () => {
      stillHere.current = false;
      queueMicrotask(() => {
        if (stillHere.current) return;
        const { drawer: current, dispatch } = useStudioStore.getState();
        const mine: DrawerTool[] = ["drawings", "quantities", "clash", "life-safety", "thermal", "surface-quality", "services"];
        if (mine.includes(current)) dispatch({ type: "closeDrawer" });
      });
    };
  }, []);

  // MEP Facility Topology state and handlers
  const showMepTopology = drawer === "services";
  const [mepTopology, setMepTopology] = useState<MepFacilityTopology | null>(null);
  const [selectedMepSegment, setSelectedMepSegment] = useState<MepSegment | null>(null);
  const [isMepLoading, setIsMepLoading] = useState(false);

  const handleToggleMepTopology = useCallback(async () => {
    const next = toggleDrawer("services");
    if (next && !mepTopology && world?.id) {
      setIsMepLoading(true);
      try {
        const data = await fetchMepTopology(world.id);
        setMepTopology(data);
      } catch (err) {
        console.warn("Failed to load MEP topology:", err);
      } finally {
        setIsMepLoading(false);
      }
    }
  }, [toggleDrawer, mepTopology, world]);

  const handleRefreshMepTopology = useCallback(async () => {
    if (!world?.id) return;
    setIsMepLoading(true);
    try {
      const data = await detectMepTopology(world.id);
      setMepTopology(data);
    } catch (err) {
      console.warn("Failed to detect MEP topology:", err);
    } finally {
      setIsMepLoading(false);
    }
  }, [world]);

  // Collaborative Telepresence & Live Spatial Markups state
  const [showCollabPresence, setShowCollabPresence] = useState(true);
  const [showMarkupModal, setShowMarkupModal] = useState(false);
  const [isPinModeActive, setIsPinModeActive] = useState(false);
  const [collabPeers, setCollabPeers] = useState<PeerPresence[]>([]);
  const [collabMarkups, setCollabMarkups] = useState<SpatialMarkup[]>([]);
  const clientIdRef = useRef<string>("");

  useEffect(() => {
    if (!clientIdRef.current) {
      clientIdRef.current = `client-${Math.random().toString(36).slice(2, 9)}`;
    }
  }, []);

  useEffect(() => {
    if (!world?.id || !showCollabPresence) return;
    let isCancelled = false;
    const syncPresence = async () => {
      try {
        const res = await sendCollabHeartbeat(world.id, {
          client_id: clientIdRef.current,
          user_name: "Collaborator",
          role: "architect",
          color: "#38bdf8",
          camera_position: [0.0, 0.0, 1.8],
          look_at: [0.0, 2.0, 1.8],
          field_of_view: 60.0,
        });
        if (!isCancelled && res?.active_peers) {
          setCollabPeers(res.active_peers);
        }
      } catch (err) {
        console.warn("Collab heartbeat sync error:", err);
      }
    };
    const loadMarkups = async () => {
      try {
        const data = await fetchCollabMarkups(world.id);
        if (!isCancelled && data?.markups) {
          setCollabMarkups(data.markups);
        }
      } catch (err) {
        console.warn("Failed to load markups:", err);
      }
    };
    void syncPresence();
    void loadMarkups();
    const interval = setInterval(() => {
      void syncPresence();
    }, 8000);
    return () => {
      isCancelled = true;
      clearInterval(interval);
    };
  }, [world, showCollabPresence]);

  const handleCreateMarkup = useCallback(
    async (payload: {
      title: string;
      description: string;
      trade: MarkupTrade;
      status: MarkupStatus;
      position: [number, number, number];
    }) => {
      if (!world?.id) return;
      const res = await createSpatialMarkup(world.id, {
        markup_type: "pin",
        trade: payload.trade,
        title: payload.title,
        description: payload.description,
        author_name: "Collaborator",
        position: payload.position,
        status: payload.status,
      });
      if (res?.markup) {
        setCollabMarkups((prev) => [...prev, res.markup]);
      }
    },
    [world],
  );

  const handleDeleteMarkup = useCallback(
    async (markupId: string) => {
      if (!world?.id) return;
      await deleteSpatialMarkup(world.id, markupId);
      setCollabMarkups((prev) => prev.filter((m) => m.markup_id !== markupId));
    },
    [world],
  );

  // The top bar shows who is here; this component owns the heartbeat.
  useEffect(() => {
    window.dispatchEvent(new CustomEvent("collab-peers", { detail: collabPeers }));
  }, [collabPeers]);
  useEffect(() => () => {
    window.dispatchEvent(new CustomEvent("collab-peers", { detail: [] }));
  }, []);

  // Architectural Section & Elevation Drawings state
  const showSectionDrawings = drawer === "drawings";
  const showTakeoffModal = drawer === "quantities";
  const showLifeSafetyModal = drawer === "life-safety";
  const showThermalModal = drawer === "thermal";

  // Surface Quality & ASTM E1155 state and handlers
  const showSurfaceQuality = drawer === "surface-quality";
  const [surfaceReport, setSurfaceReport] = useState<SurfaceQualityReport | null>(null);
  const [surfaceHeatmap, setSurfaceHeatmap] = useState<HeatmapData | null>(null);
  const [isHeatmapVisible, setIsHeatmapVisible] = useState(true);
  const [isSurfaceLoading, setIsSurfaceLoading] = useState(false);

  const handleToggleSurfaceQuality = useCallback(async () => {
    const next = toggleDrawer("surface-quality");
    if (next && !surfaceReport && world?.id) {
      setIsSurfaceLoading(true);
      try {
        const [rep, hm] = await Promise.all([
          fetchSurfaceQuality(world.id),
          fetchSurfaceHeatmap(world.id),
        ]);
        setSurfaceReport(rep);
        setSurfaceHeatmap(hm);
      } catch (err) {
        console.warn("Failed to fetch surface quality:", err);
      } finally {
        setIsSurfaceLoading(false);
      }
    }
  }, [toggleDrawer, surfaceReport, world]);

  const handleRefreshSurfaceQuality = useCallback(async () => {
    if (!world?.id) return;
    setIsSurfaceLoading(true);
    try {
      const [rep, hm] = await Promise.all([
        fetchSurfaceQuality(world.id),
        fetchSurfaceHeatmap(world.id),
      ]);
      setSurfaceReport(rep);
      setSurfaceHeatmap(hm);
    } catch (err) {
      console.warn("Failed to refresh surface quality:", err);
    } finally {
      setIsSurfaceLoading(false);
    }
  }, [world]);

  const [actionError, setActionError] = useState<string | null>(null);
  const commitTransformRef = useRef(onCommitTransform);
  const isHistoricalRef = useRef(isHistoricalVersion);
  useEffect(() => {
    commitTransformRef.current = onCommitTransform;
    isHistoricalRef.current = isHistoricalVersion;
  }, [onCommitTransform, isHistoricalVersion]);

  const handleDownloadCertificate = useCallback(async () => {
    if (!world?.id) return;
    setActionError(null);
    try {
      await downloadSurfaceCertificatePdf(world.id, world.name || "Surface Quality Audit");
    } catch (err) {
      setActionError(`Surface quality certificate download failed: ${err instanceof Error ? err.message : String(err)}`);
    }
  }, [world]);

  // Automated Issue & Clash Detection state and handlers
  const showClashes = drawer === "clash";
  const [clashReport, setClashReport] = useState<ClashReportSummary | null>(null);
  const [selectedClash, setSelectedClash] = useState<ClashItem | null>(null);
  const [isClashLoading, setIsClashLoading] = useState(false);
  const [clashFailed, setClashFailed] = useState(false);

  const handleToggleClashes = useCallback(async () => {
    const next = toggleDrawer("clash");
    if (next && !clashReport && world?.id) {
      setIsClashLoading(true);
      try {
        const report = await fetchWorldClashes(world.id);
        setClashReport(report);
        setClashFailed(false);
      } catch (err) {
        console.warn("Failed to fetch clashes:", err);
        setClashFailed(true);
      } finally {
        setIsClashLoading(false);
      }
    }
  }, [toggleDrawer, clashReport, world]);

  const handleRefreshClashes = useCallback(async () => {
    if (!world?.id) return;
    setIsClashLoading(true);
    try {
      const report = await fetchWorldClashes(world.id);
      setClashReport(report);
      setClashFailed(false);
      setSelectedClash(null);
    } catch (err) {
      console.warn("Failed to refresh clashes:", err);
      setClashFailed(true);
    } finally {
      setIsClashLoading(false);
    }
  }, [world]);

  const handleSelectClash = useCallback((clash: ClashItem | null) => {
    setSelectedClash(clash);
    controllerRef.current?.setClashMarkers(clashReport?.items ?? null, clash?.id ?? null, true);
  }, [clashReport]);

  const handleExportBcf = useCallback(async () => {
    if (!world?.id) return;
    setActionError(null);
    try {
      const blob = await downloadBcfZip(world.id);
      if (blob.size === 0) throw new Error("Server returned an empty BCF archive.");
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `world_${world.id.slice(0, 8)}_clashes.bcfzip`;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
    } catch (err) {
      setActionError(`BCF export failed: ${err instanceof Error ? err.message : String(err)}`);
    }
  }, [world]);

  const resolvedSpatialIntelligence = useMemo<SpatialIntelligenceSummary | null>(() => {
    if (spatialIntelligenceProp) return spatialIntelligenceProp;
    if (!world) return null;
    const meta = (world.metadata ?? {}) as Record<string, unknown>;
    const georef = meta.georeference ?? null;
    const style = meta.design_style ?? null;
    const env = (world.environment ?? {}) as Record<string, unknown>;
    const lighting = env.lighting ?? null;
    const plausibility = meta.physical_plausibility ?? null;
    const completeness = meta.scene_completeness ?? null;
    const envelope = meta.building_envelope ?? null;
    const sharedWalls = meta.shared_walls ?? null;
    const transforms = world.transforms ?? {};

    if (!georef && !style && !lighting && !plausibility && !completeness && !envelope && Object.keys(transforms).length === 0) {
      return null;
    }
    return {
      world_id: world.id,
      coordinate_frame: String((world as unknown as Record<string, unknown>).coordinate_frame || world.coordinate_system || "WORLD"),
      transforms_count: Object.keys(transforms).length,
      georeference: georef,
      design_style: style,
      building_envelope: envelope,
      physical_plausibility: plausibility,
      scene_completeness: completeness,
      lighting: lighting,
      shared_walls: sharedWalls,
    } as unknown as SpatialIntelligenceSummary;
  }, [spatialIntelligenceProp, world]);

  const [showSpatialIntelligence, setShowSpatialIntelligence] = useState(false);
  const [showTechnologies, setShowTechnologies] = useState(false);

  const handleGizmoModeChange = useCallback((m: TransformGizmoMode) => {
    setGizmoMode(m);
    controllerRef.current?.setTransformMode(m);
  }, []);

  const handleSnapConfigChange = useCallback((c: Partial<SnapConfig>) => {
    setSnapConfig((prev) => {
      const next = { ...prev, ...c };
      controllerRef.current?.setGizmoSnapConfig(next);
      return next;
    });
  }, []);

  const historyStack = useMemo(() => (worldId ? getWorldHistory(worldId) : null), [worldId]);
  const [historyRev, setHistoryRev] = useState(0);
  useEffect(() => {
    if (!historyStack) return;
    const gizmo = controllerRef.current?.getTransformGizmo();
    gizmo?.setHistory(historyStack);
    const update = () => setHistoryRev((v) => v + 1);
    const unsubscribe = historyStack.subscribe(update);
    update();
    return unsubscribe;
  }, [historyStack]);
  // historyRev marks a re-render after the stack changes; the values come from the stack itself.
  const canUndo = historyRev >= 0 && Boolean(historyStack?.canUndo());
  const canRedo = historyRev >= 0 && Boolean(historyStack?.canRedo());

  const handleUndo = useCallback(() => {
    const gizmo = controllerRef.current?.getTransformGizmo();
    if (!gizmo || !gizmo.undo()) return;
    const stack = historyStack;
    window.dispatchEvent(
      new CustomEvent("history-state-changed", { detail: { action: "undo", item: stack?.peekRedo() ?? null } }),
    );
    if (stack?.pendingRemote) {
      void stack.pendingRemote.then((ok) => {
        if (ok) window.dispatchEvent(new CustomEvent("world-history-committed", { detail: { worldId } }));
      });
    }
  }, [historyStack, worldId]);

  const handleRedo = useCallback(() => {
    const gizmo = controllerRef.current?.getTransformGizmo();
    if (!gizmo || !gizmo.redo()) return;
    const stack = historyStack;
    window.dispatchEvent(
      new CustomEvent("history-state-changed", { detail: { action: "redo", item: stack?.peekUndo() ?? null } }),
    );
    if (stack?.pendingRemote) {
      void stack.pendingRemote.then((ok) => {
        if (ok) window.dispatchEvent(new CustomEvent("world-history-committed", { detail: { worldId } }));
      });
    }
  }, [historyStack, worldId]);
  const [ortho, setOrtho] = useState(false);
  const [showDims, setShowDims] = useState(true);
  const [layersOpen, setLayersOpen] = useState(false);
  // Gaussian Splatting & Hybrid Viewport (Track C)
  const [showSplatOverlay, setShowSplatOverlay] = useState(false);
  const [splatMetadata, setSplatMetadata] = useState<SplatMetadata | null>(null);
  const [splatLoadedCount, setSplatLoadedCount] = useState(0);
  const [isSplatLoading, setIsSplatLoading] = useState(false);
  const [splatVisibility, setSplatVisibility] = useState(true);
  const [splatOpacity, setSplatOpacity] = useState(1.0);
  const [splatScaleMultiplier, setSplatScaleMultiplier] = useState(1.0);
  const [hybridRenderMode, setHybridRenderMode] = useState<HybridRenderMode>("hybrid");

  const [gridVisible, setGridVisible] = useState(true);
  const [isMeasuring, setIsMeasuring] = useState(false);
  const [isContextLost, setIsContextLost] = useState(false);
  const [stats, setStats] = useState<ViewportStatistics>({
    points: 0,
    canonicalPoints: 0,
    renderedPoints: 0,
    isLODSampled: false,
    pointMode: "none",
    cameras: 0,
    entities: 0,
    isContextLost: false,
  });
  const [isolatedSpaceId, setIsolatedSpaceId] = useState<string | null>(null);
  const [activeLevel, setActiveLevel] = useState<number | null>(null);
  const [camInfo, setCamInfo] = useState<CameraInfo | null>(null);
  const [pointSize, setPointSize] = useState<number>(DEFAULT_POINT_SIZE);
  const [pointColorMode, setPointColorMode] = useState<PointColorMode>("height");
  const [clipState, setClipState] = useState<ClippingState>({ axis: null, ratio: 0.5, inverted: false });
  const [clipPos, setClipPos] = useState<number | null>(null);

  const recon = world?.metadata?.reconstruction;
  const reconStatus = recon?.registration_status?.toLowerCase();
  const isReconFailed = reconStatus === "failed";
  const isReconPartial =
    reconStatus === "partial" ||
    ((recon?.cameras_input ?? 0) > (recon?.cameras_registered ?? 0) &&
      (recon?.cameras_registered ?? 0) > 0);
  const isUnscaled =
    world?.metadata?.scale?.state === "unscaled" ||
    world?.metadata?.scale?.state === "nominal";
  // Metres are only claimed (scale bar, dimension labels) when the world states a metric or authored scale.
  // Map-imported worlds (metadata.geo) are metric by construction: OSM coordinates are metres from the anchor.
  const metersKnown = resolveUnitContext(world).basis !== "unknown" || Boolean((world?.metadata as { geo?: unknown } | undefined)?.geo);

  // Initialize Three.js Controller (once; callbacks go through refs)
  useEffect(() => {
    if (!containerRef.current) return;

    const controller = new WorldSceneController(containerRef.current);
    controllerRef.current = controller;

    controller.setCallbacks({
      onSelect: (id) => onSelectRef.current(id),
      onMultiSelect: (ids) => onSelectEntitiesRef.current?.(ids),
      onMeasure: (res) => {
        onMeasureRef.current?.(res);
      },
      onCameraChange: setCamInfo,
      onContextLossChange: (lost) => {
        setIsContextLost(lost);
      },
      onTransformCommit: (entityId, before, after) => {
        const commit = commitTransformRef.current;
        if (!commit || isHistoricalRef.current) {
          controller.revertEntityTransform(entityId, before);
          return;
        }
        setActionError(null);
        const q = new Quaternion().setFromEuler(new Euler(...after.rotation));
        const [x, y, z] = after.position;
        void commit(entityId, { position: { x, y, z }, rotation: { w: q.w, x: q.x, y: q.y, z: q.z } }).catch((err: unknown) => {
          controller.getTransformGizmo()?.discardLastHistory();
          controller.revertEntityTransform(entityId, before);
          setActionError(`Transform could not be saved and was reverted: ${err instanceof Error ? err.message : String(err)}`);
        });
      },
    });

    return () => {
      controller.dispose();
      controllerRef.current = null;
    };
  }, []);

  // Storey selector -> 3D: isolating a storey hides everything that does not belong to it (children and hosted openings included).
  useEffect(() => {
    const target = isolateStorey && activeStorey !== "all" ? resolvedStoreys?.find((s) => s.storey_id === activeStorey) : undefined;
    if (!target) {
      controllerRef.current?.setStoreyFilter(null, false);
      return;
    }
    const members = new Set<string>([target.storey_id, ...target.room_ids, ...target.entity_ids]);
    let added = true;
    while (added) {
      added = false;
      for (const e of Object.values(world?.entities ?? {})) {
        const cp = (e.custom_properties ?? {}) as Record<string, unknown>;
        if (!members.has(e.id) && [e.parent_id, cp.room_id, cp.host_wall_id].some((id) => typeof id === "string" && members.has(id))) {
          members.add(e.id);
          added = true;
        }
      }
    }
    controllerRef.current?.setStoreyFilter(members, true);
  }, [activeStorey, isolateStorey, resolvedStoreys, world]);

  // The transform gizmo exists only in Edit mode.
  const studioMode = useStudioStore((s) => s.mode);
  useEffect(() => {
    controllerRef.current?.setTransformGizmoEnabled(studioMode === "edit");
  }, [studioMode]);

  // mode derives from modeProp ?? modeState

  const changeMode = useCallback((next: ViewMode) => {
    setModeState(next);
    storeMode(next);
    onModeChange?.(next);
  }, [onModeChange]);

  const changeCutaway = useCallback((on: boolean) => {
    setCutawayState(on);
    onCutawayChange?.(on);
  }, [onCutawayChange]);

  // Sync data into scene
  useEffect(() => {
    const controller = controllerRef.current;
    if (!controller) return;

    if (world) {
      controller.loadWorldData(world, points, cameras, mesh, { structurePoints, suppressLegacy: unplaced });
      setStats(controller.getStatistics());
      setHasShell(controller.hasShell());
      setHasEntities(controller.hasEntities());
      if (controller.hasOutdoor()) {
        const o = controller.getOutdoorSummary();
        setOutdoorInfo({ summary: outdoorSummary(o.parts), total: o.parts.length, imported: o.imported, generated: o.generated, skipped: o.skipped });
      } else {
        setOutdoorInfo(null);
      }
    }
  }, [world, points, cameras, mesh, structurePoints, unplaced]);

  // The point layer is swapped inside the controller when "Full point cloud" changes: refresh the HUD counts.
  useEffect(() => {
    const controller = controllerRef.current;
    if (controller) setStats(controller.getStatistics());
  }, [layers.fullCloud]);

  // View mode / cutaway / hidden entities (re-applied after every data load so a rebuilt shell keeps them)
  useEffect(() => {
    controllerRef.current?.setRenderMode(viewModeToRender(mode));
  }, [mode, world, points, cameras, mesh, structurePoints, unplaced]);

  useEffect(() => {
    controllerRef.current?.setCutaway(cutaway);
  }, [cutaway, world, points, cameras, mesh, structurePoints, unplaced]);

  useEffect(() => {
    controllerRef.current?.setHiddenEntities(hiddenEntityIds ?? null);
  }, [hiddenEntityIds, world, points, cameras, mesh, structurePoints, unplaced]);

  useEffect(() => {
    controllerRef.current?.setShowDimensions(showDims && metersKnown);
  }, [showDims, metersKnown, world, points, cameras, mesh, structurePoints, unplaced]);

  // Sync spatial query filtering
  useEffect(() => {
    const controller = controllerRef.current;
    if (!controller) return;
    controller.applyEntityFilter(queryMatchingIds ?? null);
  }, [queryMatchingIds]);

  // Sync external selection (e.g. from nav panel or inspector) without re-firing callbacks
  useEffect(() => {
    const controller = controllerRef.current;
    if (!controller) return;
    if (selectedEntityIds && selectedEntityIds.length > 1) {
      controller.setSelectedEntities(selectedEntityIds);
    } else {
      controller.selectEntity(selectedEntityId, true, false, true);
    }
  }, [selectedEntityId, selectedEntityIds]);

  // Sync external camera/evidence focus (re-run once cameras load so deep-links frame properly)
  useEffect(() => {
    const controller = controllerRef.current;
    if (!controller || !highlightedEvidenceId) return;
    controller.flyToCamera(highlightedEvidenceId);
  }, [highlightedEvidenceId, cameras]);

  // Multi-Epoch 4D Temporal overlay: colour entities and display volumetric change clusters
  useEffect(() => {
    const controller = controllerRef.current;
    if (!controller) return;
    if (showTemporalDiff && effectiveTemporalDiff) {
      controller.setTemporalOverlay(effectiveTemporalDiff.changes, temporalSplitRatio);
      controller.setTemporalClusters(effectiveTemporalDiff.spatial_clusters ?? null);
    } else {
      controller.setTemporalOverlay(null);
      controller.setTemporalClusters(null);
    }
  }, [showTemporalDiff, effectiveTemporalDiff, temporalSplitRatio, world, points, cameras, mesh]);

  // Quality overlay: colour entities by band. Re-applied after every scene rebuild, cleared when off.
  useEffect(() => {
    controllerRef.current?.setBandOverlay(typeof bandOverlay === "object" && bandOverlay !== null ? bandOverlay as Record<string, string> : null);
  }, [bandOverlay, world, points, cameras, mesh]);

  // The first layers (e.g. cameras off in Simple mode) must reach the scene, which starts from its own defaults.
  useEffect(() => {
    if (initialLayers) controllerRef.current?.setLayerVisibility({ ...layers });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [world]);


  // Clash perception: sync 3D markers with ThreeScene
  useEffect(() => {
    const controller = controllerRef.current;
    if (!controller) return;
    if (showClashes && clashReport) {
      controller.setClashMarkers(clashReport.items, selectedClash?.id ?? null, false);
    } else {
      controller.setClashMarkers(null, null);
    }
  }, [showClashes, clashReport, selectedClash, world, points, cameras, mesh]);

  useEffect(() => {
    const controller = controllerRef.current;
    if (!controller) return;
    if (showSurfaceQuality && surfaceHeatmap && isHeatmapVisible) {
      controller.setSurfaceQualityHeatmap(surfaceHeatmap.points, true);
    } else {
      controller.setSurfaceQualityHeatmap(null, false);
    }
  }, [showSurfaceQuality, surfaceHeatmap, isHeatmapVisible]);

  useEffect(() => {
    if (frameSignal > 0) controllerRef.current?.frameAll();
  }, [frameSignal]);

  // Listen for custom frame and spatial manipulation events
  useEffect(() => {
    const handleFlyToEntity = (e: Event) => {
      const customEvent = e as CustomEvent<{ id: string }>;
      if (customEvent.detail?.id) controllerRef.current?.flyToEntity(customEvent.detail.id);
    };
    const handleFlyToCamera = (e: Event) => {
      const customEvent = e as CustomEvent<{ id: string }>;
      if (customEvent.detail?.id) controllerRef.current?.flyToCamera(customEvent.detail.id);
    };
    const handleFlyToPosition = (e: Event) => {
      const customEvent = e as CustomEvent<{ x: number; y: number; z: number }>;
      if (customEvent.detail) controllerRef.current?.flyToPosition(customEvent.detail.x, customEvent.detail.y, customEvent.detail.z);
    };
    const handleIsolateSpace = (e: Event) => {
      const customEvent = e as CustomEvent<{ id: string | null }>;
      const id = customEvent.detail?.id ?? null;
      controllerRef.current?.isolateSpace(id);
      setIsolatedSpaceId(id);
    };
    const handleFilterLevel = (e: Event) => {
      const customEvent = e as CustomEvent<{ levelIndex: number | null }>;
      const lvl = customEvent.detail?.levelIndex ?? null;
      controllerRef.current?.setLevelFilter(lvl);
      setActiveLevel(lvl);
    };
    const handlePreviewCorrection = (e: Event) => {
      const customEvent = e as CustomEvent<{
        entityId: string;
        type?: string;
        confidence?: number | null;
        transform?: { position?: { x: number; y: number; z: number } };
      }>;
      if (customEvent.detail) {
        controllerRef.current?.setCorrectionPreview(
          customEvent.detail.entityId,
          customEvent.detail.type,
          customEvent.detail.confidence,
          customEvent.detail.transform
        );
      }
    };
    const handleClearCorrectionPreview = () => {
      controllerRef.current?.clearCorrectionPreview();
    };
    const handleRequestCameraPose = () => {
      const pose = controllerRef.current?.getCameraPose();
      if (pose) {
        window.dispatchEvent(new CustomEvent("viewport-camera-pose-response", { detail: pose }));
      }
    };
    const handleFlyToBookmark = (e: Event) => {
      const customEvent = e as CustomEvent<{
        position: [number, number, number];
        target: [number, number, number];
      }>;
      if (customEvent.detail?.position && customEvent.detail?.target) {
        controllerRef.current?.flyToBookmark(customEvent.detail.position, customEvent.detail.target);
      }
    };

    window.addEventListener("frame-entity", handleFlyToEntity as EventListener);
    window.addEventListener("frame-camera", handleFlyToCamera as EventListener);
    window.addEventListener("frame-position", handleFlyToPosition as EventListener);
    window.addEventListener("isolate-space", handleIsolateSpace as EventListener);
    window.addEventListener("filter-level", handleFilterLevel as EventListener);
    window.addEventListener("preview-correction", handlePreviewCorrection as EventListener);
    window.addEventListener("clear-correction-preview", handleClearCorrectionPreview as EventListener);
    window.addEventListener("request-viewport-camera-pose", handleRequestCameraPose as EventListener);
    window.addEventListener("fly-to-bookmark", handleFlyToBookmark as EventListener);

    return () => {
      window.removeEventListener("frame-entity", handleFlyToEntity as EventListener);
      window.removeEventListener("frame-camera", handleFlyToCamera as EventListener);
      window.removeEventListener("frame-position", handleFlyToPosition as EventListener);
      window.removeEventListener("isolate-space", handleIsolateSpace as EventListener);
      window.removeEventListener("filter-level", handleFilterLevel as EventListener);
      window.removeEventListener("preview-correction", handlePreviewCorrection as EventListener);
      window.removeEventListener("clear-correction-preview", handleClearCorrectionPreview as EventListener);
      window.removeEventListener("request-viewport-camera-pose", handleRequestCameraPose as EventListener);
      window.removeEventListener("fly-to-bookmark", handleFlyToBookmark as EventListener);
    };
  }, []);

  // Sync layer & grid visibility to the Three.js controller outside state updaters
  useEffect(() => {
    controllerRef.current?.setLayerVisibility(layers);
  }, [layers]);

  useEffect(() => {
    controllerRef.current?.setGridVisible(gridVisible);
  }, [gridVisible]);

  // Toggle Layer Helper
  const toggleLayer = useCallback((key: keyof ViewportLayers) => {
    setLayers((prev) => ({ ...prev, [key]: !prev[key] }));
  }, []);

  const toggleGrid = useCallback(() => {
    setGridVisible((prev) => !prev);
  }, []);

  const toggleMeasure = useCallback(() => {
    setIsMeasuring((prev) => {
      const next = !prev;
      controllerRef.current?.setMeasurementMode(next);
      if (!next) {
        onMeasurementChange?.(null);
      }
      return next;
    });
  }, [onMeasurementChange]);

  const handlePreset = useCallback((preset: ViewPreset) => {
    controllerRef.current?.setViewPreset(preset);
  }, []);

  const handleFit = useCallback(() => controllerRef.current?.frameAll(), []);

  const handleResetCamera = useCallback(() => {
    controllerRef.current?.setViewPreset("isometric");
    controllerRef.current?.frameAll(true);
  }, []);

  const handleFocus = useCallback(() => {
    if (selectedEntityId) controllerRef.current?.flyToEntity(selectedEntityId);
  }, [selectedEntityId]);

  const handleFrameAll = useCallback(() => {
    if (selectedEntityId) {
      controllerRef.current?.flyToEntity(selectedEntityId);
    } else {
      controllerRef.current?.frameAll();
    }
  }, [selectedEntityId]);

  const pickTool = useCallback((next: PointerTool) => {
    setTool(next);
    if (next !== "walk") {
      setIsTourPlaying(false);
    }
    controllerRef.current?.setPointerTool(next);
  }, []);

  const changeProjection = useCallback((nextOrtho: boolean) => {
    setOrtho(nextOrtho);
    controllerRef.current?.setOrthographic(nextOrtho);
  }, []);

  const handleScreenshot = useCallback(() => {
    const url = controllerRef.current?.captureImage();
    if (!url) return;
    const a = document.createElement("a");
    a.href = url;
    a.download = `${worldId ?? "reality-viewport"}.png`;
    a.click();
  }, [worldId]);

  // Fetch Gaussian Splatting metadata and stream buffer if available
  useEffect(() => {
    if (!worldId) return;
    let cancelled = false;
    fetchSplatMetadata(worldId)
      .then(async (meta) => {
        if (cancelled) return;
        setSplatMetadata(meta);
        if (meta.available && meta.splat_count > 0) {
          setIsSplatLoading(true);
          try {
            const buffer = await fetchSplatBuffer(worldId);
            if (!cancelled && controllerRef.current) {
              const cloud = controllerRef.current.loadSplatsFromBuffer(buffer, "splat");
              setSplatLoadedCount(cloud.count);
            }
          } catch (err) {
            console.warn("[Splats] Failed to stream splats:", err);
          } finally {
            if (!cancelled) setIsSplatLoading(false);
          }
        }
      })
      .catch((err) => {
        console.warn("[Splats] Failed to load splat metadata:", err);
      });

    return () => {
      cancelled = true;
    };
  }, [worldId]);

  const handleGenerateSplats = useCallback(async () => {
    if (!worldId) return;
    setIsSplatLoading(true);
    try {
      await generateWorldSplats(worldId);
      const meta = await fetchSplatMetadata(worldId);
      setSplatMetadata(meta);
      const buffer = await fetchSplatBuffer(worldId);
      if (controllerRef.current) {
        const cloud = controllerRef.current.loadSplatsFromBuffer(buffer, "splat");
        setSplatLoadedCount(cloud.count);
        setShowSplatOverlay(true);
      }
    } finally {
      setIsSplatLoading(false);
    }
  }, [worldId]);

  const handleUploadSplats = useCallback(async (file: File) => {
    if (!worldId) return;
    setIsSplatLoading(true);
    try {
      await uploadWorldSplats(worldId, file);
      const meta = await fetchSplatMetadata(worldId);
      setSplatMetadata(meta);
      const buffer = await fetchSplatBuffer(worldId);
      if (controllerRef.current) {
        const cloud = controllerRef.current.loadSplatsFromBuffer(buffer, "splat");
        setSplatLoadedCount(cloud.count);
        setShowSplatOverlay(true);
      }
    } finally {
      setIsSplatLoading(false);
    }
  }, [worldId]);

  const handleToggleSplatVisibility = useCallback((vis: boolean) => {
    setSplatVisibility(vis);
    controllerRef.current?.setSplatVisibility(vis);
  }, []);

  const handleSetSplatOpacity = useCallback((op: number) => {
    setSplatOpacity(op);
    controllerRef.current?.setSplatOpacity(op);
  }, []);

  const handleSetSplatScaleMultiplier = useCallback((scale: number) => {
    setSplatScaleMultiplier(scale);
    controllerRef.current?.setSplatScale(scale);
  }, []);

  const handleSetHybridMode = useCallback((m: HybridRenderMode) => {
    setHybridRenderMode(m);
    controllerRef.current?.setHybridRenderMode(m);
  }, []);

  // Fetch navigation data when entering walk mode
  useEffect(() => {
    if (tool !== "walk" || !worldId) return;
    let cancelled = false;
    fetchWorldNavigation(worldId)
      .then((data) => {
        if (!cancelled && data) {
          setNavData(data);
        }
      })
      .catch((err) => {
        console.warn("[Walkthrough] Failed to load navigation data:", err);
      });
    return () => {
      cancelled = true;
    };
  }, [tool, worldId]);

  // Walkthrough animation and player position loop
  useEffect(() => {
    if (tool !== "walk") return;

    let animationFrameId: number;
    let lastTime = performance.now();
    let lastStateUpdateTime = 0;
    let elapsedTour = tourElapsedSeconds;

    const loop = (currentTime: number) => {
      const dt = Math.min((currentTime - lastTime) / 1000, 0.1);
      lastTime = currentTime;

      const controller = controllerRef.current;
      if (controller) {
        if (isTourPlaying && navData?.recommended_tour && navData.recommended_tour.keyframes.length > 0) {
          elapsedTour += dt * tourSpeed;
          const total = navData.recommended_tour.total_duration_seconds;
          if (elapsedTour >= total) {
            elapsedTour = total;
            setIsTourPlaying(false);
          }
          const interpolated = interpolateTourPose(navData.recommended_tour, elapsedTour);
          controller.setWalkPose(
            interpolated.position[0],
            interpolated.position[1],
            interpolated.position[2],
            interpolated.yawRad,
            interpolated.pitchRad
          );

          if (currentTime - lastStateUpdateTime > 33) {
            lastStateUpdateTime = currentTime;
            setTourElapsedSeconds(elapsedTour);
            setTourNarration(interpolated.narration);
            setActiveRoomName(interpolated.currentRoom);
            setWalkPlayerPos(interpolated.position);
            setWalkPlayerYaw(interpolated.yawRad);
          }
        } else {
          if (currentTime - lastStateUpdateTime > 50) {
            lastStateUpdateTime = currentTime;
            const pose = controller.getWalkPose();
            setWalkPlayerPos(pose.position);
            setWalkPlayerYaw(pose.yawRad);
            if (navData?.rooms && navData.rooms.length > 0) {
              const detected = detectActiveRoom(pose.position, navData.rooms);
              setActiveRoomName(detected ? detected.name : "");
            }
          }
        }
      }

      animationFrameId = requestAnimationFrame(loop);
    };

    animationFrameId = requestAnimationFrame(loop);
    return () => {
      cancelAnimationFrame(animationFrameId);
    };
  }, [tool, isTourPlaying, navData, tourSpeed]);

  const handleToggleTourPlay = useCallback(() => {
    setIsTourPlaying((prev) => {
      if (!prev) {
        const total = navData?.recommended_tour?.total_duration_seconds ?? 0;
        if (tourElapsedSeconds >= total - 0.1) {
          setTourElapsedSeconds(0);
        }
      }
      return !prev;
    });
  }, [navData, tourElapsedSeconds]);

  const handleNextStop = useCallback(() => {
    if (!navData?.recommended_tour?.keyframes || navData.recommended_tour.keyframes.length === 0) return;
    const kfs = navData.recommended_tour.keyframes;
    const nextKf = kfs.find((kf) => (kf.transition_seconds + kf.dwell_seconds) > tourElapsedSeconds + 0.5);
    const targetKf = nextKf || kfs[kfs.length - 1];
    controllerRef.current?.setWalkPose(
      targetKf.position[0],
      targetKf.position[1],
      targetKf.position[2],
      targetKf.yaw_rad,
      targetKf.pitch_rad
    );
    setWalkPlayerPos(targetKf.position);
    setWalkPlayerYaw(targetKf.yaw_rad);
    setActiveRoomName(targetKf.room_name);
    setTourNarration(targetKf.narration || "");
  }, [navData, tourElapsedSeconds]);

  const handlePrevStop = useCallback(() => {
    if (!navData?.recommended_tour?.keyframes || navData.recommended_tour.keyframes.length === 0) return;
    const kfs = navData.recommended_tour.keyframes;
    const targetKf = kfs[0];
    setTourElapsedSeconds(0);
    controllerRef.current?.setWalkPose(
      targetKf.position[0],
      targetKf.position[1],
      targetKf.position[2],
      targetKf.yaw_rad,
      targetKf.pitch_rad
    );
    setWalkPlayerPos(targetKf.position);
    setWalkPlayerYaw(targetKf.yaw_rad);
    setActiveRoomName(targetKf.room_name);
    setTourNarration(targetKf.narration || "");
  }, [navData]);

  const handleSelectBookmark = useCallback((bmk: SpatialBookmark) => {
    setIsTourPlaying(false);
    controllerRef.current?.setWalkPose(
      bmk.position[0],
      bmk.position[1],
      bmk.position[2],
      bmk.yaw_rad,
      bmk.pitch_rad
    );
    setWalkPlayerPos(bmk.position);
    setWalkPlayerYaw(bmk.yaw_rad);
    if (bmk.room_name) setActiveRoomName(bmk.room_name);
  }, []);

  const handleAddBookmark = useCallback(
    async (name: string) => {
      if (!worldId) return;
      const controller = controllerRef.current;
      const pose = controller ? controller.getWalkPose() : { position: walkPlayerPos, yawRad: walkPlayerYaw, pitchRad: 0 };
      const room = navData?.rooms ? detectActiveRoom(pose.position, navData.rooms) : null;
      try {
        const saved = await createWorldBookmark(worldId, {
          name,
          position: pose.position,
          yaw_rad: pose.yawRad,
          pitch_rad: pose.pitchRad,
          room_name: room?.name,
          room_id: room?.room_id,
        });
        setNavData((prev) => {
          if (!prev) return prev;
          const updatedBookmarks = [...(prev.suggested_bookmarks || []), saved];
          return { ...prev, suggested_bookmarks: updatedBookmarks };
        });
      } catch (err) {
        console.error("[Walkthrough] Failed to save bookmark:", err);
      }
    },
    [worldId, walkPlayerPos, walkPlayerYaw, navData]
  );

  // A tool opened by a ?panel= link never went through its button, so load its data here (and again per world).
  useEffect(() => {
    void Promise.resolve().then(() => {
      const { drawer: current } = useStudioStore.getState();
      if (current === "clash") void handleRefreshClashes();
      else if (current === "surface-quality") void handleRefreshSurfaceQuality();
      else if (current === "services") void handleRefreshMepTopology();
    });
  }, [handleRefreshClashes, handleRefreshSurfaceQuality, handleRefreshMepTopology]);

  // The four screening tools share one "Checks" drawer.
  const checks = [
    ["clash", "Clashes", handleToggleClashes],
    ["life-safety", "Life safety", () => openDrawer("life-safety")],
    ["thermal", "Thermal", () => openDrawer("thermal")],
    ["surface-quality", "Surface quality", handleToggleSurfaceQuality],
  ] as const;
  const checkTool = checks.find(([tool]) => tool === drawer)?.[0];

  // Keyboard Shortcuts
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      // Avoid intercepting input/textarea
      if (
        e.target instanceof HTMLInputElement ||
        e.target instanceof HTMLTextAreaElement ||
        e.target instanceof HTMLSelectElement
      ) {
        return;
      }

      if (e.key === "f" || e.key === "F") {
        e.preventDefault();
        // F frames the selection, or everything when nothing is selected. (1-4 belong to the workstation's views.)
        if (selectedEntityId) window.dispatchEvent(new CustomEvent("frame-entity", { detail: { id: selectedEntityId } }));
        else handleFrameAll();
      } else if (e.key === "0") {
        e.preventDefault();
        handleResetCamera();
      } else if (e.key === "b" || e.key === "B") {
        toggleLayer("bounds");
      } else if (e.key === "w" || e.key === "W") {
        toggleLayer("walls");
      } else if (e.key === "t" || e.key === "T") {
        toggleLayer("topology");
      } else if (e.key === "g" || e.key === "G") {
        toggleGrid();
      } else if (e.key === "m" || e.key === "M") {
        toggleMeasure();
      } else if (e.key === "o" || e.key === "O") {
        toggleLayer("oversized");
      } else if (e.key === "u" || e.key === "U") {
        toggleLayer("uncertainty");
      } else if (e.key === "c" || e.key === "C") {
        changeCutaway(!cutaway);
      } else if (e.key === "Escape") {
        if (isMeasuring) {
          toggleMeasure();
        } else if (isolatedSpaceId) {
          controllerRef.current?.isolateSpace(null);
          setIsolatedSpaceId(null);
        } else {
          onSelectEntity(null);
        }
      }
    };

    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [handleFrameAll, handleResetCamera, toggleLayer, toggleGrid, toggleMeasure, changeCutaway, cutaway, isMeasuring, isolatedSpaceId, onSelectEntity, selectedEntityId]);

  // Scale bar + axis gizmo (derived from the camera the controller reports)
  const scale = useMemo(() => (camInfo && metersKnown ? niceScale(camInfo.metersPerPx, 110) : null), [camInfo, metersKnown]);
  const axes = useMemo(() => (camInfo ? axisGizmo(camInfo.right, camInfo.up) : null), [camInfo]);
  const inspectedCamera = useMemo(() => {
    if (!highlightedEvidenceId || !cameras?.cameras) return null;
    return (
      cameras.cameras.find(
        (c) => c.evidence_id === highlightedEvidenceId || c.id === highlightedEvidenceId,
      ) ?? null
    );
  }, [highlightedEvidenceId, cameras]);
  // Read back after the scene effects above have run: what is drawn decides the block legend line.
  const [hasBlocks, setHasBlocks] = useState(false);
  useEffect(() => {
    const controller = controllerRef.current;
    if (controller) setHasBlocks(controller.hasBlocks());
  }, [mode, layers, world, points, cameras, mesh, structurePoints, unplaced, hiddenEntityIds]);

  // from the record, not from what has loaded: the line must be there as soon as a picture can appear
  const hasPhotoShapes = Object.keys(world?.entities ?? {}).some((id) => furnitureRecord(world, id));
  const legend = hasModes ? legendFor(viewModeToRender(mode), hasBlocks, hasPhotoShapes).filter((item) => hasShell || !item.hatch) : [];

  return (
    <div className="flex h-full w-full select-none flex-col overflow-hidden bg-[var(--bg-base)]">
      {/* Mode tabs: Realistic | Wireframe | Confidence. One canonical world, three materials. */}
      {chrome && (
      <div className="flex shrink-0 items-center justify-center px-3 py-2" style={{ borderBottom: "1px solid var(--border-subtle)" }}>
        <div
          role="group"
          aria-label="Viewport mode"
          data-testid="render-mode-group"
          title={hasModes ? undefined : NO_SHELL_REASON}
          className="flex min-w-0 max-w-full items-center gap-1 rounded-lg p-1"
          style={PANEL}
        >
          {VIEW_MODES.map(({ id, label }) => {
            const selected = hasModes && mode === id;
            return (
              <button
                key={id}
                type="button"
                data-testid={`render-mode-${id}`}
                aria-pressed={selected}
                disabled={!hasModes}
                onClick={() => changeMode(id)}
                className="h-8 w-[104px] min-w-0 truncate rounded-md px-1 text-xs xl:text-sm font-medium transition-colors disabled:cursor-not-allowed cursor-pointer"
                style={{
                  color: !hasModes ? "var(--text-tertiary)" : selected ? "var(--accent)" : "var(--text-secondary)",
                  background: selected ? "var(--accent-subtle)" : "transparent",
                  border: `1px solid ${selected ? "var(--accent-border)" : "transparent"}`,
                }}
              >
                {label}
              </button>
            );
          })}
        </div>
      </div>
      )}

      <div className="relative min-h-0 flex-1">
        {/* 3D Canvas Mount Point */}
        <div
          ref={containerRef}
          className={`w-full h-full ${
            isMeasuring ? "cursor-crosshair" : tool === "pan" ? "cursor-move" : "cursor-grab active:cursor-grabbing"
          }`}
        />

        {/* Top left: stats + state badges */}
        <div className="absolute top-3 left-3 z-10 flex flex-wrap items-center gap-2 max-w-[calc(100%-6rem)] pointer-events-none">
          <div
            className="flex items-center gap-3 px-3 py-1.5 rounded-md text-xs font-mono-num"
            style={{ ...PANEL, color: "var(--text-secondary)" }}
          >
            {stats.pointMode === "structure" ? (
              <span
                data-testid="point-mode-structure"
                title={`${stats.renderedPoints.toLocaleString()} structure points (room corners, opening corners, dimension points). The dense cloud${stats.canonicalPoints > 0 ? ` (${stats.canonicalPoints.toLocaleString()} points)` : ""} is hidden: turn on "Full point cloud" to see it.`}
              >
                {stats.renderedPoints.toLocaleString()} structure pts
              </span>
            ) : stats.pointMode === "decimated" ? (
              <span
                className="text-[var(--info)]"
                data-testid="point-mode-decimated"
                title={`Cloud thinned to ${stats.renderedPoints.toLocaleString()} of ${stats.canonicalPoints.toLocaleString()} points. No structure points were reported. Turn on "Full point cloud" to see all of it.`}
              >
                {stats.renderedPoints.toLocaleString()} / {stats.canonicalPoints.toLocaleString()} pts (thinned)
              </span>
            ) : stats.isLODSampled ? (
              <span
                className="text-[var(--info)]"
                title={`${stats.renderedPoints.toLocaleString()} rendered / ${stats.canonicalPoints.toLocaleString()} canonical points (LOD strided for interactive WebGL rendering)`}
              >
                {stats.renderedPoints.toLocaleString()} / {stats.canonicalPoints.toLocaleString()} pts (LOD)
              </span>
            ) : (
              <span>{stats.points.toLocaleString()} pts</span>
            )}
            <span>{stats.entities} entities</span>
            <span>{stats.cameras} cameras</span>
          </div>

          {stats.canonicalPoints > 0 && (
            <button
              type="button"
              data-testid="full-point-cloud-toggle"
              aria-pressed={layers.fullCloud}
              onClick={() => toggleLayer("fullCloud")}
              title="Show every point of the dense cloud instead of only the structure points"
              className="pointer-events-auto flex items-center gap-1.5 rounded-md px-2.5 py-1.5 text-xs font-mono cursor-pointer"
              style={{
                ...PANEL,
                color: layers.fullCloud ? "var(--accent)" : "var(--text-secondary)",
                background: layers.fullCloud ? "var(--accent-subtle)" : PANEL.background,
              }}
            >
              <Eye className="h-3.5 w-3.5" aria-hidden />
              Full point cloud
            </button>
          )}

          {layers.points && stats.canonicalPoints > 0 && (
            <div
              data-testid="point-cloud-controls"
              className="pointer-events-auto flex items-center gap-2 rounded-md px-2.5 py-1 text-[10px] font-mono"
              style={{ ...PANEL, color: "var(--text-secondary)" }}
            >
              <label className="flex items-center gap-1.5">
                <span>Size</span>
                <input
                  type="range"
                  aria-label="Point size"
                  min={MIN_POINT_SIZE}
                  max={MAX_POINT_SIZE}
                  step={0.005}
                  value={pointSize}
                  onChange={(e) => {
                    const next = Number(e.target.value);
                    setPointSize(next);
                    controllerRef.current?.setPointDisplayOptions({ pointSize: next });
                  }}
                  className="w-16 accent-[var(--accent)] cursor-pointer"
                />
              </label>
              <select
                aria-label="Point color mode"
                value={pointColorMode}
                onChange={(e) => {
                  const next = e.target.value as PointColorMode;
                  setPointColorMode(next);
                  controllerRef.current?.setPointDisplayOptions({ colorMode: next });
                }}
                className="h-5 rounded border border-[var(--border)] bg-[var(--bg-base)] px-1 text-[10px] text-[var(--text-primary)]"
              >
                <option value="height">Color: Height</option>
                <option value="distance">Color: Distance</option>
                <option value="default">Color: Uniform</option>
              </select>
            </div>
          )}

          {/* Section / Clipping Plane Controls */}
          <div
            data-testid="section-clipping-controls"
            className="pointer-events-auto flex items-center gap-1.5 rounded-md px-2.5 py-1 text-[10px] font-mono"
            style={{ ...PANEL, color: "var(--text-secondary)" }}
          >
            <Scissors className="h-3 w-3 text-[var(--accent)]" aria-hidden />
            <span>Clip</span>
            <select
              aria-label="Clipping axis"
              value={clipState.axis ?? ""}
              onChange={(e) => {
                const axis = (e.target.value || null) as ClippingAxis | null;
                const next = { ...clipState, axis };
                setClipState(next);
                const res = controllerRef.current?.setClippingPlane(next) ?? null;
                setClipPos(res ? res.position : null);
              }}
              className="h-5 rounded border border-[var(--border)] bg-[var(--bg-base)] px-1 text-[10px] text-[var(--text-primary)]"
            >
              <option value="">Off</option>
              <option value="y">Y (Horizontal)</option>
              <option value="x">X (Section)</option>
              <option value="z">Z (Section)</option>
            </select>
            {clipState.axis && (
              <>
                <input
                  type="range"
                  aria-label="Clipping plane position"
                  min={0}
                  max={1}
                  step={0.01}
                  value={clipState.ratio}
                  onChange={(e) => {
                    const next = { ...clipState, ratio: Number(e.target.value) };
                    setClipState(next);
                    const res = controllerRef.current?.setClippingPlane(next) ?? null;
                    setClipPos(res ? res.position : null);
                  }}
                  className="w-16 accent-[var(--accent)] cursor-pointer"
                />
                <button
                  type="button"
                  onClick={() => {
                    const next = { ...clipState, inverted: !clipState.inverted };
                    setClipState(next);
                    const res = controllerRef.current?.setClippingPlane(next) ?? null;
                    setClipPos(res ? res.position : null);
                  }}
                  title="Flip clipping direction"
                  className="rounded border border-[var(--border)] px-1 py-0.5 text-[9px] hover:text-[var(--text-primary)] cursor-pointer"
                >
                  Flip
                </button>
                {clipPos !== null && (
                  <span className="text-[var(--accent)]">
                    {clipPos.toFixed(2)}{metersKnown ? "m" : "u"}
                  </span>
                )}
              </>
            )}
          </div>

          {outdoorInfo && (
            <div
              className="flex flex-col gap-0.5 px-3 py-1.5 rounded-md text-xs font-mono-num"
              style={{ ...PANEL, color: "var(--text-secondary)" }}
              data-testid="outdoor-hud"
              title="Massing proxies from map data: footprints are real map outlines, heights and furniture sizes are defaults unless tagged."
            >
              <span>{outdoorInfo.summary}</span>
              {outdoorInfo.imported > 0 && (
                <span className="text-[10px] text-[var(--text-tertiary)]">approximate - imported from OpenStreetMap (c) OpenStreetMap contributors</span>
              )}
              {outdoorInfo.generated > 0 && (
                <span className="text-[10px] text-[var(--text-tertiary)]">{outdoorInfo.generated} generated (not captured), drawn translucent</span>
              )}
              {outdoorInfo.skipped > 0 && (
                <span className="text-[10px] text-[var(--warning)]">{outdoorInfo.skipped} without geometry not drawn</span>
              )}
            </div>
          )}

          {queryMatchingIds !== null && (
            <div className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-md text-xs font-mono bg-[var(--accent-subtle)] border border-[var(--accent-border)] text-[var(--accent)]">
              <span>Query: {queryMatchingIds.size} matching</span>
            </div>
          )}

          {selectedEntityIds && selectedEntityIds.length > 1 && (
            <div className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-md text-xs font-mono bg-[var(--accent-subtle)] border border-[var(--accent-border)] text-[var(--accent)] pointer-events-auto">
              <span>{selectedEntityIds.length} selected</span>
              <span className="text-[10px] text-[var(--text-secondary)]">(Shift+click)</span>
              <button
                type="button"
                onClick={() => {
                  onSelectEntities?.([]);
                  onSelectEntity(null);
                }}
                className="ml-1 text-[var(--text-primary)] underline cursor-pointer text-[10px]"
              >
                Clear
              </button>
            </div>
          )}

          {isolatedSpaceId && (
            <div className="flex items-center gap-2 px-3 py-1.5 rounded-md text-xs font-mono bg-[var(--info-subtle)] border border-[var(--info)] text-[var(--info)] pointer-events-auto">
              <span>Isolated Space: {isolatedSpaceId}</span>
              <button
                type="button"
                onClick={() => {
                  controllerRef.current?.isolateSpace(null);
                  setIsolatedSpaceId(null);
                }}
                className="text-[var(--text-primary)] ml-1 underline cursor-pointer text-[10px]"
              >
                Exit [Esc]
              </button>
            </div>
          )}

          {activeLevel !== null && (
            <div className="flex items-center gap-2 px-3 py-1.5 rounded-md text-xs font-mono bg-[var(--info-subtle)] border border-[var(--info)] text-[var(--info)] pointer-events-auto">
              <span>Level {activeLevel} Filter</span>
              <button
                type="button"
                onClick={() => {
                  controllerRef.current?.setLevelFilter(null);
                  setActiveLevel(null);
                }}
                className="text-[var(--text-primary)] ml-1 underline cursor-pointer text-[10px]"
              >
                Reset
              </button>
            </div>
          )}

          {isMeasuring && (
            <div className="flex items-center gap-2 px-3 py-1.5 rounded-md text-xs font-mono bg-[var(--accent-subtle)] border border-[var(--accent)] text-[var(--accent)] pointer-events-auto">
              <Ruler className="w-3.5 h-3.5" />
              <span>Measuring: pick points in the viewport</span>
              <button type="button" onClick={toggleMeasure} className="text-[var(--text-secondary)] ml-1 cursor-pointer" aria-label="Stop measuring">
                <X className="w-3 h-3" />
              </button>
            </div>
          )}
          {isReconPartial && (
            <div
              className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-md text-xs font-mono bg-[var(--warning-subtle)] border border-[var(--warning)] text-[var(--warning)] pointer-events-auto"
              role="status"
            >
              <AlertTriangle className="w-3.5 h-3.5" />
              <span>
                Partial Reconstruction: {recon?.cameras_registered ?? 0}/{recon?.cameras_input ?? 0} cams registered
              </span>
            </div>
          )}

          {isUnscaled && !isReconFailed && (
            <div
              className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-md text-xs font-mono"
              style={{ ...PANEL, color: "var(--text-secondary)" }}
              title="Spatial model scale is unconstrained or nominal. Relative proportions are accurate, absolute dimensions carry scale variance."
            >
              <span className="w-1.5 h-1.5 rounded-full bg-[var(--warning)]" />
              <span>Scale Unconstrained</span>
            </div>
          )}
        </div>

        {/* Interactive 3D Transform Gizmo Toolbar */}
        {actionError && (
          <div
            role="alert"
            data-testid="transform-error-banner"
            className="absolute top-14 left-1/2 -translate-x-1/2 z-30 flex items-center gap-2 rounded-md border border-[var(--error)]/50 bg-[var(--bg-surface)] px-3 py-1.5 text-xs text-[var(--error)] shadow-lg pointer-events-auto"
          >
            <span>{actionError}</span>
            <button type="button" onClick={() => setActionError(null)} className="opacity-70 hover:opacity-100 cursor-pointer" aria-label="Dismiss error">×</button>
          </div>
        )}

        {studioMode === "edit" && !isHistoricalVersion && selectedEntityId && tool === "select" && (
          <div className="absolute top-14 left-1/2 -translate-x-1/2 z-20 pointer-events-auto">
            <TransformGizmoToolbar
              mode={gizmoMode}
              onModeChange={handleGizmoModeChange}
              snapConfig={snapConfig}
              onSnapConfigChange={handleSnapConfigChange}
              selectedEntityId={selectedEntityId}
              onUndo={handleUndo}
              onRedo={handleRedo}
              canUndo={canUndo}
              canRedo={canRedo}
            />
          </div>
        )}

        {/* Gaussian Splats & Hybrid Viewport Overlay (Track C) */}
        {showSplatOverlay && (
          <SplatControlsOverlay
            metadata={splatMetadata}
            loadedCount={splatLoadedCount}
            isLoaded={splatLoadedCount > 0}
            isLoading={isSplatLoading}
            visibility={splatVisibility}
            opacity={splatOpacity}
            scaleMultiplier={splatScaleMultiplier}
            hybridMode={hybridRenderMode}
            onToggleVisibility={handleToggleSplatVisibility}
            onSetOpacity={handleSetSplatOpacity}
            onSetScaleMultiplier={handleSetSplatScaleMultiplier}
            onSetHybridMode={handleSetHybridMode}
            onGenerateSplats={handleGenerateSplats}
            onUploadSplats={handleUploadSplats}
            onClose={() => setShowSplatOverlay(false)}
          />
        )}

        {/* Walk Mode First-Person HUD & MiniMap (Track B) */}
        {tool === "walk" && (
          <>
            <WalkthroughHUD
              navData={navData}
              activeRoomName={activeRoomName}
              isTourPlaying={isTourPlaying}
              tourElapsedSeconds={tourElapsedSeconds}
              tourTotalSeconds={navData?.recommended_tour?.total_duration_seconds || 0}
              tourNarration={tourNarration}
              tourSpeed={tourSpeed}
              onToggleTourPlay={handleToggleTourPlay}
              onNextStop={handleNextStop}
              onPrevStop={handlePrevStop}
              onSetTourSpeed={setTourSpeed}
              onSelectBookmark={handleSelectBookmark}
              onAddBookmark={handleAddBookmark}
              onExitWalkMode={() => pickTool("select")}
            />

            <MiniMapOverlay
              navData={navData}
              cameraPos={walkPlayerPos}
              cameraYaw={walkPlayerYaw}
              activeRoomName={activeRoomName}
              onNavigateToPoint={(x, z) => {
                setIsTourPlaying(false);
                controllerRef.current?.setWalkPose(x, 1.65, z);
                setWalkPlayerPos([x, 1.65, z]);
              }}
              onSelectBookmark={handleSelectBookmark}
            />

            {/* Mobile Touch Navigation Guide */}
            <div className="pointer-events-none absolute inset-x-0 bottom-16 z-10 flex justify-between px-8 text-[11px] font-mono opacity-80 md:hidden">
              <div className="rounded-md px-2.5 py-1 backdrop-blur-xs" style={{ ...PANEL, color: "var(--text-secondary)" }}>✣ Left 50%: Move</div>
              <div className="rounded-md px-2.5 py-1 backdrop-blur-xs" style={{ ...PANEL, color: "var(--text-secondary)" }}>◎ Right 50%: Look</div>
            </div>
          </>
        )}

        {/* Interactive Measurement HUD Card */}
        {isMeasuring && (
          <MeasurementPanel
            worldId={worldId ?? null}
            world={world}
            getController={getController}
            onClose={toggleMeasure}
          />
        )}

        {/* Multi-Storey Building Level Selector Overlay */}
        {showStoreys && resolvedStoreys && (
          <div className="absolute top-20 left-4 z-20 w-56 pointer-events-auto">
            <StoreySelector
              storeys={resolvedStoreys}
              activeStoreyId={activeStorey}
              onSelectStorey={(id) => {
                setActiveStoreyIdState(id);
                onSelectStoreyProp?.(id);
              }}
              isolateActiveStorey={isolateStorey}
              onToggleIsolate={setIsolateStorey}
            />
          </div>
        )}

        {/* Next-Best-View Intelligent Capture Planner Overlay */}
        {showCapturePlan && resolvedCapturePlan && (
          <div className="absolute top-20 right-14 z-20 w-80 max-h-[75vh] overflow-y-auto pointer-events-auto">
            <CapturePlanPanel
              plan={resolvedCapturePlan}
              selectedViewpointId={selectedCaptureViewpointId}
              onSelectViewpoint={(id) => {
                setSelectedCaptureViewpointId(id);
                onSelectCaptureViewpointProp?.(id);
              }}
              showCameraCones={showCameraCones}
              onToggleCameraCones={setShowCameraCones}
            />
          </div>
        )}

        {/* Multi-Epoch Temporal Diff Comparison Slider Overlay */}
        {showTemporalDiff && (effectiveTemporalDiff || isTemporalLoading) && (
          <div className="absolute bottom-16 left-1/2 -translate-x-1/2 z-20 w-[480px] max-w-[calc(100%-2rem)] pointer-events-auto">
            <TemporalDiffSlider
              diff={effectiveTemporalDiff}
              splitRatio={temporalSplitRatio}
              onSplitRatioChange={(r) => {
                setTemporalSplitRatio(r);
                controllerRef.current?.setTemporalSplitRatio(r);
              }}
              availableEpochs={availableEpochs}
              onSelectEpochs={handleSelectEpochs}
              isLoading={isTemporalLoading}
              selectedEntityId={selectedEntityId}
              onSelectEntity={(id) => {
                onSelectEntity(id);
                onSelectTemporalEntityProp?.(id);
              }}
            />
          </div>
        )}

        {/* Spatial Intelligence Overlay */}
        {showSpatialIntelligence && resolvedSpatialIntelligence && (
          <div
            className={`absolute top-14 ${showStoreys && resolvedStoreys && resolvedStoreys.length > 0 ? "left-48" : "left-3"} z-20 w-[360px] max-w-[calc(100%-2rem)] pointer-events-auto`}
          >
            <SpatialIntelligencePanel summary={resolvedSpatialIntelligence} />
          </div>
        )}

        {/* 50 Technologies Evaluation Overlay */}
        {showTechnologies && (
          <div className="absolute top-14 right-3 z-30 w-[420px] max-w-[calc(100%-2rem)] pointer-events-auto">
            <TechnologiesPanel onClose={() => setShowTechnologies(false)} />
          </div>
        )}

        {/* Real-Time Collaborative Telepresence Bar */}
        {showCollabPresence && world && (
          <div className="absolute top-3 left-1/2 -translate-x-1/2 z-30 pointer-events-auto">
            <CollabPresenceBar
              activeMarkupCount={collabMarkups.length}
              onOpenMarkups={() => setShowMarkupModal(true)}
              onAddPin={() => setIsPinModeActive((prev) => !prev)}
              isPinModeActive={isPinModeActive}
            />
          </div>
        )}

        {/* Collaborative Spatial Markups & BCF Modal */}
        {showMarkupModal && (
          <SpatialMarkupModal
            worldId={world?.id ?? ""}
            markups={collabMarkups}
            isOpen={showMarkupModal}
            onClose={() => setShowMarkupModal(false)}
            onCreateMarkup={handleCreateMarkup}
            onDeleteMarkup={handleDeleteMarkup}
          />
        )}

        {/* MEP Facility Topology Panel Overlay */}
        <AnalyzeDrawer tool="services" title="Services">
          <MepTopologyPanel
            worldId={world?.id ?? ""}
            topology={mepTopology}
            selectedSegmentId={selectedMepSegment?.segment_id ?? null}
            onSelectSegment={setSelectedMepSegment}
            onRefresh={handleRefreshMepTopology}
            isOpen={showMepTopology}
            isLoading={isMepLoading}
          />
        </AnalyzeDrawer>

        {/* Bill of Quantities (BoQ) & Material Takeoff Modal */}
        <AnalyzeDrawer tool="quantities" title="Quantities">
          <TakeoffScheduleModal
            worldId={world?.id ?? ""}
            projectName={world?.name || "Architectural Reality Model"}
            isOpen={showTakeoffModal}
          />
        </AnalyzeDrawer>

        {/* Architectural Section & Elevation Drawings Modal */}
        <AnalyzeDrawer tool="drawings" title="Drawings">
          <SectionDrawingModal
            worldId={world?.id ?? ""}
            projectName={world?.name || "Architectural Reality Model"}
            isOpen={showSectionDrawings}
          />
        </AnalyzeDrawer>

        {/* Multi-Trade Clash Perception & BCF Export Overlay */}
        <AnalyzeDrawer
          tool={checkTool ?? "clash"}
          title="Checks"
          switcher={
            <div role="group" aria-label="Checks" className="flex shrink-0 flex-wrap gap-1 border-b border-border px-3 py-2">
              {checks.map(([tool, label, pick]) => (
                <button
                  key={tool}
                  type="button"
                  aria-pressed={drawer === tool}
                  onClick={() => {
                    if (drawer !== tool) pick();
                  }}
                  className={`cursor-pointer rounded border px-2 py-1 text-xs ${drawer === tool ? "border-accent text-accent" : "border-border text-fg-muted hover:text-fg"}`}
                >
                  {label}
                </button>
              ))}
            </div>
          }
        >
          {showClashes && (
            <ClashDetectionPanel
              report={clashReport}
              selectedClashId={selectedClash?.id ?? null}
              onSelectClash={handleSelectClash}
              onExportBcf={handleExportBcf}
              onRefreshClashes={handleRefreshClashes}
              isLoading={isClashLoading}
              failed={clashFailed}
            />
          )}
          {showLifeSafetyModal && (
            <LifeSafetyAccessibilityModal
              worldId={world?.id ?? ""}
              projectName={world?.name || "Architectural Reality Model"}
              isOpen={showLifeSafetyModal}
            />
          )}
          {showThermalModal && (
            <ThermalEnvelopeModal
              worldId={world?.id ?? ""}
              projectName={world?.name || "Architectural Reality Model"}
              isOpen={showThermalModal}
            />
          )}
          {showSurfaceQuality && (
            <SurfaceQualityPanel
              report={surfaceReport}
              heatmap={surfaceHeatmap}
              isHeatmapVisible={isHeatmapVisible}
              onToggleHeatmap={setIsHeatmapVisible}
              onRefreshQuality={handleRefreshSurfaceQuality}
              onDownloadCertificate={handleDownloadCertificate}
              isLoading={isSurfaceLoading}
            />
          )}
        </AnalyzeDrawer>{/* checks */}

        {/* Top right: XYZ axis gizmo */}
        {axes && (
          <svg
            width="64" height="64" viewBox="-32 -32 64 64"
            className="absolute top-3 right-3 z-10 pointer-events-none"
            role="img" aria-label="Axis gizmo"
          >
            {(["x", "y", "z"] as const).map((k) => {
              const [dx, dy] = axes[k];
              const color = k === "x" ? "var(--error)" : k === "y" ? "var(--success)" : "var(--info)";
              return (
                <g key={k}>
                  <line x1="0" y1="0" x2={dx * 22} y2={-dy * 22} stroke={color} strokeWidth="1.5" />
                  <text x={dx * 28} y={-dy * 28 + 3} textAnchor="middle" fontSize="9" fontFamily="var(--font-mono)" fill={color}>
                    {k.toUpperCase()}
                  </text>
                </g>
              );
            })}
          </svg>
        )}

        {/* Right edge: slim vertical tool column */}
        <div
          className="absolute right-3 top-20 z-10 flex flex-col items-center gap-0.5 rounded-lg p-1"
          // The open Analyze drawer is fixed, 420px wide on the right: step out from under it so tools can be switched.
          style={drawer ? { ...PANEL, right: "min(428px, calc(100% - 44px))" } : PANEL}
          role="toolbar"
          aria-label="Viewport tools"
          aria-orientation="vertical"
        >
          <IconButton label="Select (click to inspect, drag to orbit)" active={tool === "select"} onClick={() => pickTool("select")}>
            <MousePointer2 className="w-4 h-4" />
          </IconButton>
          <IconButton label="Pan (drag to move the view)" active={tool === "pan"} onClick={() => pickTool("pan")}>
            <Hand className="w-4 h-4" />
          </IconButton>
          <IconButton label="Orbit (drag to rotate, no selection)" active={tool === "orbit"} onClick={() => pickTool("orbit")}>
            <Orbit className="w-4 h-4" />
          </IconButton>
          <IconButton
            label="Walk mode (eye-height first person, collide with walls)"
            active={tool === "walk"}
            onClick={() => pickTool("walk")}
            data-testid="tool-walk"
          >
            <Footprints className="w-4 h-4" />
          </IconButton>
          <div className="my-0.5 h-px w-5" style={{ background: "var(--border)" }} />
          <IconButton label="Zoom in" onClick={() => controllerRef.current?.zoomBy(0.75)}>
            <ZoomIn className="w-4 h-4" />
          </IconButton>
          <IconButton label="Zoom out" onClick={() => controllerRef.current?.zoomBy(1 / 0.75)}>
            <ZoomOut className="w-4 h-4" />
          </IconButton>
          <div className="my-0.5 h-px w-5" style={{ background: "var(--border)" }} />
          <IconButton label="Camera frustums" active={layers.cameras} onClick={() => toggleLayer("cameras")}>
            <Camera className="w-4 h-4" />
          </IconButton>
          <IconButton label="Measure [M]" active={isMeasuring} onClick={toggleMeasure}>
            <Ruler className="w-4 h-4" />
          </IconButton>
          {resolvedStoreys && resolvedStoreys.length > 0 && (
            <>
              <div className="my-0.5 h-px w-5" style={{ background: "var(--border)" }} />
              <IconButton
                label="Storey levels selector"
                active={showStoreys}
                onClick={() => setShowStoreys((v) => !v)}
              >
                <Layers className="w-4 h-4 text-accent" />
              </IconButton>
            </>
          )}
          {resolvedCapturePlan && resolvedCapturePlan.recommended_viewpoints.length > 0 && (
            <>
              <div className="my-0.5 h-px w-5" style={{ background: "var(--border)" }} />
              <IconButton
                label="Next-best-view capture plan"
                active={showCapturePlan}
                onClick={() => setShowCapturePlan((v) => !v)}
              >
                <Compass className="w-4 h-4 text-warning" />
              </IconButton>
            </>
          )}
          {(effectiveTemporalDiff || world?.id) && (
            <>
              <div className="my-0.5 h-px w-5" style={{ background: "var(--border)" }} />
              <IconButton
                label="4D As-Built Temporal Delta & Epoch Comparison"
                active={showTemporalDiff}
                onClick={handleToggleTemporal}
              >
                <History className="w-4 h-4 text-warning" />
              </IconButton>
            </>
          )}
          {world?.id && (
            <>
              <div className="my-0.5 h-px w-5" style={{ background: "var(--border)" }} />
              <IconButton
                label="Automated Issue & Clash Detection (BCF 2.1) — Preliminary"
                active={showClashes}
                onClick={handleToggleClashes}
              >
                <div className="relative">
                  <ShieldAlert className="w-4 h-4 text-error" />
                  {clashReport && clashReport.total_clashes > 0 && (
                    <span className="absolute -top-1 -right-1 w-2 h-2 rounded-full bg-error ring-1 ring-base" />
                  )}
                </div>
              </IconButton>

              <IconButton
                label="Surface Quality & ASTM E1155"
                active={showSurfaceQuality}
                onClick={handleToggleSurfaceQuality}
              >
                <Ruler className="w-4 h-4 text-accent" />
              </IconButton>

              <IconButton
                label="Bill of Quantities & Material Takeoff (CSI MasterFormat)"
                active={showTakeoffModal}
                onClick={() => openDrawer("quantities")}
              >
                <Calculator className="w-4 h-4 text-accent" />
              </IconButton>

              <IconButton
                label="Architectural Sections & Elevations (DXF/SVG)"
                active={showSectionDrawings}
                onClick={() => openDrawer("drawings")}
              >
                <FileText className="w-4 h-4 text-accent" />
              </IconButton>

              <IconButton
                label="Real-Time Collaborative Telepresence & Markups"
                active={showCollabPresence}
                onClick={() => setShowCollabPresence((v) => !v)}
              >
                <Users className="w-4 h-4 text-accent" />
              </IconButton>

              <IconButton
                label="MEP & Conduit Routing Topology (IFC4x3)"
                active={showMepTopology}
                onClick={handleToggleMepTopology}
              >
                <Network className="w-4 h-4 text-accent" />
              </IconButton>
            </>
          )}
          {resolvedSpatialIntelligence && (
            <>
              <div className="my-0.5 h-px w-5" style={{ background: "var(--border)" }} />
              <IconButton
                label="Spatial Intelligence (georeference, style, envelope, physics)"
                active={showSpatialIntelligence}
                onClick={() => setShowSpatialIntelligence((v) => !v)}
              >
                <Globe className="w-4 h-4 text-success" />
              </IconButton>
              <IconButton
                label="50 Open-Source Technologies Catalog & Benchmarking"
                active={showTechnologies}
                onClick={() => setShowTechnologies((v) => !v)}
              >
                <Cpu className="w-4 h-4 text-accent" />
              </IconButton>
            </>
          )}
        </div>

        {/* Bottom centre: compact toolbar */}
        <div className="absolute bottom-3 left-1/2 z-10 -translate-x-1/2 max-w-[calc(100%-1.5rem)]">
          {layersOpen && (
            <div
              className="mb-2 mx-auto w-[320px] max-w-full rounded-lg p-2 text-xs"
              style={{ ...PANEL, color: "var(--text-secondary)" }}
              role="group"
              aria-label="Layers and views"
            >
              <div className="mb-1.5 flex items-center gap-1">
                <span className="mr-1 text-[var(--text-tertiary)]">View</span>
                {([["isometric", "Iso"], ["top", "Top"], ["front", "Front"], ["side", "Side"]] as const).map(([p, l]) => (
                  <button
                    key={p}
                    type="button"
                    onClick={() => handlePreset(p)}
                    className="h-6 rounded px-2 font-mono hover:bg-[var(--bg-hover)] cursor-pointer"
                  >
                    {l}
                  </button>
                ))}
              </div>
              <div className="grid grid-cols-2 gap-x-3 gap-y-1">
                {([
                  ["points", "Points", layers.points, () => toggleLayer("points"), Eye],
                  ["entities", "Entities", layers.entities, () => toggleLayer("entities"), Box],
                  ["walls", "Walls [W]", layers.walls, () => toggleLayer("walls"), Layers],
                  ["topology", "Topology [T]", layers.topology, () => toggleLayer("topology"), Workflow],
                  ["bounds", "Bounds [B]", Boolean(layers.bounds), () => toggleLayer("bounds"), Box],
                  ["grid", "Grid [G]", gridVisible, toggleGrid, Grid],
                  ["oversized", "Noise [O]", layers.oversized, () => toggleLayer("oversized"), AlertTriangle],
                  ["uncertainty", "Uncertainty [U]", layers.uncertainty, () => toggleLayer("uncertainty"), Sparkles],
                ] as const).map(([key, label, on, fn, Icon]) => (
                  <button
                    key={key}
                    type="button"
                    aria-pressed={on}
                    onClick={fn}
                    className="flex h-7 items-center gap-1.5 rounded px-1.5 text-left cursor-pointer hover:bg-[var(--bg-hover)]"
                    style={{ color: on ? "var(--accent)" : "var(--text-tertiary)" }}
                  >
                    <Icon className="w-3.5 h-3.5" />
                    <span>{label}</span>
                  </button>
                ))}
              </div>
            </div>
          )}
          <div className="flex items-center justify-center gap-0.5 rounded-lg p-1" style={PANEL} role="toolbar" aria-label="Camera and scene">
            <IconButton label="Isometric view" onClick={() => handlePreset("isometric")}>
              <Box className="w-4 h-4" />
            </IconButton>
            <IconButton label="Fit to scene [F]" onClick={handleFit}>
              <Maximize2 className="w-4 h-4" />
            </IconButton>
            <IconButton label="Reset camera [0]" onClick={handleResetCamera}>
              <RotateCcw className="w-4 h-4" />
            </IconButton>
            <IconButton label={selectedEntityId ? "Focus selected [F]" : "Focus selected (select something first)"} disabled={!selectedEntityId} onClick={handleFocus}>
              <Crosshair className="w-4 h-4" />
            </IconButton>
            <IconButton label="Save screenshot (PNG)" onClick={handleScreenshot}>
              <Download className="w-4 h-4" />
            </IconButton>
            <IconButton
              label={splatLoadedCount > 0 ? `Gaussian Splats (${formatSplatCount(splatLoadedCount)})` : "Gaussian Splats (3DGS)"}
              active={showSplatOverlay}
              onClick={() => setShowSplatOverlay((v) => !v)}
            >
              <Sparkles className="w-4 h-4" />
            </IconButton>
            <div className="mx-0.5 h-5 w-px" style={{ background: "var(--border)" }} />
            <IconButton
              label={hasShell ? "Cutaway: hide ceiling and camera-facing walls [C]" : "Cutaway needs a reconstructed room shell"}
              active={hasShell && cutaway}
              disabled={!hasShell}
              onClick={() => changeCutaway(!cutaway)}
            >
              <Scissors className="w-4 h-4" />
            </IconButton>
            {mode === "wireframe" && hasShell && metersKnown && (
              <IconButton label="Room dimensions (bounding length, width, height)" active={showDims} onClick={() => setShowDims((v) => !v)}>
                <MoveHorizontal className="w-4 h-4" />
              </IconButton>
            )}
            <IconButton label="Layers and views" active={layersOpen} onClick={() => setLayersOpen((v) => !v)}>
              <Layers className="w-4 h-4" />
            </IconButton>
            <div className="mx-0.5 h-5 w-px" style={{ background: "var(--border)" }} />
            <select
              aria-label="Camera projection"
              value={ortho ? "ortho" : "persp"}
              onChange={(e) => changeProjection(e.target.value === "ortho")}
              className="h-8 rounded border-0 bg-transparent px-1 text-xs cursor-pointer"
              style={{ color: "var(--text-secondary)" }}
            >
              <option value="persp" style={{ background: "var(--bg-surface)" }}>Perspective</option>
              <option value="ortho" style={{ background: "var(--bg-surface)" }}>Orthographic</option>
            </select>
          </div>
        </div>

        {/* Bottom left: legend / honest no-shell notice */}
        {!hasNoWorldData && !unplaced && (!hasModes || legend.length > 0) && (
          <div
            className="absolute bottom-16 left-3 z-10 max-w-[240px] rounded-md px-2.5 py-2 text-[11px] leading-snug pointer-events-none"
            style={PANEL}
            data-testid="render-mode-legend"
          >
            {!hasModes ? (
              <span className="text-[var(--warning)]">{NO_SHELL_REASON}</span>
            ) : (
              <ul className="space-y-1">
                {legend.map((item) => (
                  <li key={item.label} className="flex items-center gap-2 text-[var(--text-secondary)]">
                    <span
                      className="inline-block h-3 w-5 shrink-0 rounded-sm border border-[var(--border)]"
                      style={{
                        background: item.hatch
                          ? `repeating-linear-gradient(45deg, rgb(${item.color.join(",")}) 0 3px, rgba(0,0,0,0.55) 3px 5px)`
                          : `rgb(${item.color.join(",")})`,
                      }}
                    />
                    {item.label}
                  </li>
                ))}
              </ul>
            )}
          </div>
        )}

        {/* Bottom right: metric scale bar, camera orientation, and camera inspection (+ uncertainty legend when on) */}
        <div className="absolute bottom-16 right-3 z-10 flex flex-col items-end gap-2 pointer-events-none">
          {inspectedCamera && (
            <div
              data-testid="camera-inspection-pill"
              className="pointer-events-auto flex items-center gap-2 rounded-md px-2.5 py-1.5 text-[10px] font-mono"
              style={{ ...PANEL, color: "var(--text-primary)" }}
            >
              <Camera className="h-3.5 w-3.5 shrink-0 text-[var(--accent)]" />
              <span>
                Cam{" "}
                <strong className="text-[var(--accent)]">
                  {inspectedCamera.evidence_id || inspectedCamera.id || highlightedEvidenceId}
                </strong>
                {" · "}
                ({inspectedCamera.position_m.map((n) => n.toFixed(2)).join(", ")})
                {metersKnown ? " m" : " u"}
              </span>
              {onSelectEvidence && (
                <button
                  type="button"
                  onClick={() => onSelectEvidence(null)}
                  aria-label="Clear camera inspection"
                  className="rounded p-0.5 text-[var(--text-tertiary)] hover:text-[var(--text-primary)] cursor-pointer"
                >
                  <X className="h-3 w-3" />
                </button>
              )}
            </div>
          )}
          {layers.uncertainty && (
            <div className="px-2.5 py-1.5 rounded-md text-[10px] font-mono flex items-center gap-2" style={{ ...PANEL, color: "var(--text-secondary)" }}>
              <span>Confidence:</span>
              <span className="h-2 w-2 rounded-full" style={{ background: "var(--conf-low)" }} />
              <span>Low</span>
              <span className="h-2 w-2 rounded-full" style={{ background: "var(--conf-high)" }} />
              <span>High</span>
              <span className="h-2 w-2 rounded-full" style={{ background: "var(--conf-unknown)" }} />
              <span>Unknown</span>
            </div>
          )}
          {scale ? (
            <div className="flex flex-col items-end gap-1 text-[10px] font-mono" style={{ color: "var(--text-secondary)" }} aria-label="Scale bar">
              <span>
                {camInfo ? `Az ${Math.round(camInfo.azimuthDeg)}° · El ${Math.round(camInfo.elevationDeg)}° · ` : ""}
                {formatMeters(scale.meters)}
              </span>
              <div style={{ width: scale.px, height: 6, borderLeft: "1px solid var(--text-secondary)", borderRight: "1px solid var(--text-secondary)", borderBottom: "1px solid var(--text-secondary)" }} />
            </div>
          ) : !metersKnown ? (
            <span className="text-[10px] font-mono text-[var(--text-tertiary)]">
              {camInfo ? `Az ${Math.round(camInfo.azimuthDeg)}° · El ${Math.round(camInfo.elevationDeg)}° · ` : ""}
              scale unknown (model units)
            </span>
          ) : null}
        </div>

      {/* WebGL Context Loss Banner Overlay */}
      {isContextLost && (
        <div
          className="absolute inset-0 z-30 flex flex-col items-center justify-center p-8 text-center bg-[var(--bg-base)]/95 pointer-events-auto"
          role="alert"
          aria-live="assertive"
        >
          <div className="w-14 h-14 rounded-full flex items-center justify-center bg-warning/40 border border-warning/40 text-warning mb-4 shadow-inner">
            <AlertTriangle className="w-7 h-7 text-warning animate-pulse" />
          </div>
          <h3 className="text-base font-semibold text-fg mb-2 tracking-wide">
            WebGL Context Lost
          </h3>
          <p className="text-xs text-fg-muted max-w-lg mb-4 leading-relaxed">
            The GPU graphics context was reclaimed or interrupted by the operating system.
            Interaction is temporarily paused to preserve spatial data integrity.
          </p>
          <div className="flex items-center gap-2 px-3 py-1.5 rounded bg-surface border border-line-subtle text-xs font-mono text-fg-muted">
            <div className="w-3 h-3 border-2 border-warning border-t-transparent rounded-full animate-spin" />
            <span>Awaiting WebGL context restoration...</span>
          </div>
        </div>
      )}

      {/* Loading Overlay */}
      {isLoading && (
        <div className="absolute inset-0 z-20 flex flex-col items-center justify-center bg-[var(--bg-base)]/80 backdrop-blur-sm">
          <div className="w-10 h-10 border-2 border-[var(--accent)] border-t-transparent rounded-full animate-spin mb-4" />
          <p className="text-sm font-medium text-fg">{loadingMessage}</p>
          <span className="text-xs text-fg-subtle mt-1 font-mono">Consuming canonical WorldIR stream</span>
        </div>
      )}

      {/* Explicit Failed Reconstruction State Overlay */}
      {!isLoading && isReconFailed && (
        <div
          className="absolute inset-0 z-10 flex flex-col items-center justify-center p-8 text-center bg-[var(--bg-base)]/92 pointer-events-auto"
          role="alert"
        >
          <div className="w-14 h-14 rounded-full flex items-center justify-center bg-error/40 border border-error/40 text-error mb-4 shadow-inner">
            <AlertTriangle className="w-7 h-7 text-error" />
          </div>
          <h3 className="text-base font-semibold text-fg mb-2 tracking-wide">
            Spatial Reconstruction Failed
          </h3>
          <p className="text-xs text-fg-muted max-w-lg mb-6 leading-relaxed">
            The canonical reconstruction pipeline did not produce calibrated 3D geometry for this world.
            {(recon as { note?: string } | undefined)?.note
              ? ` Diagnostic reason: ${(recon as { note?: string }).note}`
              : " Multi-view camera registration or feature matching failed to converge."}
          </p>
          {onOpenRoomConstruction && (
            <button
              type="button"
              onClick={onOpenRoomConstruction}
              className="flex items-center gap-2 px-4 py-2 rounded-md bg-error hover:bg-error text-on-accent font-semibold text-xs transition-all cursor-pointer shadow-lg shadow-error/20"
            >
              <Workflow className="w-4 h-4" />
              <span>Open Construction Pipeline</span>
            </button>
          )}
        </div>
      )}

      {/* The photos could not be placed in one 3D space: say so, with the engine's own reasons and advice */}
      {!isLoading && !isReconFailed && unplaced && captureQuality && (
        <div
          className="absolute inset-0 z-10 flex flex-col items-center justify-center p-8 text-center bg-[var(--bg-base)]/90 pointer-events-auto"
          role="alert"
          data-testid="capture-insufficient"
        >
          <div className="w-14 h-14 rounded-full flex items-center justify-center bg-warning/40 border border-warning/40 text-warning mb-4 shadow-inner">
            <AlertTriangle className="w-7 h-7 text-warning" />
          </div>
          <h3 className="text-base font-semibold text-fg mb-2 tracking-wide">
            {captureTitle(captureQuality)}
          </h3>
          {captureQuality.message && (
            <p className="text-xs text-fg-muted max-w-lg mb-3 leading-relaxed" data-testid="capture-insufficient-message">
              {captureQuality.message}
            </p>
          )}
          {captureQuality.advice.length > 0 && (
            <ul className="max-w-lg space-y-1 text-left text-xs text-fg-muted list-disc pl-5" data-testid="capture-insufficient-advice" aria-label="What to do next">
              {captureQuality.advice.map((a) => (
                <li key={a}>{a}</li>
              ))}
            </ul>
          )}
        </div>
      )}

      {/* Explicit Empty State when no world data exists (honest, never fake) */}
      {!isLoading && loadFailure && (
        <div className="absolute inset-0 z-10 flex items-center justify-center p-8 bg-[var(--bg-base)]/90 pointer-events-auto">
          <StateBlock kind="error" title="Couldn't load this world" reason={loadFailure} action={onRetryLoad ? { label: "Retry", onClick: onRetryLoad } : undefined} />
        </div>
      )}
      {!isLoading && !loadFailure && !isReconFailed && !unplaced && (hasNoWorldData || (!world && stats.points === 0)) && (
        <div className="absolute inset-0 z-10 flex flex-col items-center justify-center p-8 text-center bg-[var(--bg-base)]/90 pointer-events-auto">
          <div className="w-14 h-14 rounded-full flex items-center justify-center bg-surface border border-line-subtle text-fg-muted mb-4 shadow-inner">
            <Box className="w-7 h-7 text-[var(--accent)]" />
          </div>
          <h3 className="text-base font-semibold text-fg mb-2 tracking-wide">
            No 3D Reconstructed World Available
          </h3>
          <p className="text-xs text-fg-muted max-w-lg mb-6 leading-relaxed">
            Reality Engine never synthesizes fake world geometry. A 3D world is generated via the
            canonical spatial pipeline: <strong className="text-fg">Capture Session</strong> → <strong className="text-fg">SfM Perception</strong> → <strong className="text-fg">Interior Compilation</strong> → <strong className="text-fg">Reality Studio</strong>.
          </p>
          {onOpenRoomConstruction && (
            <div className="flex flex-col sm:flex-row items-center gap-3">
              <button
                type="button"
                onClick={onOpenRoomConstruction}
                className="flex items-center gap-2 px-4 py-2 rounded-md bg-[var(--primary)] text-on-primary font-semibold text-xs hover:bg-[var(--primary-hover)] transition-all cursor-pointer shadow-lg shadow-[var(--primary)]/20"
              >
                <Layers className="w-4 h-4" />
                <span>Construct Space / Compile IR</span>
              </button>
            </div>
          )}
        </div>
      )}

      </div>
    </div>
  );
}
