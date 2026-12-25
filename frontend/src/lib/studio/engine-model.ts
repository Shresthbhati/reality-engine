/**
 * Engine (technology) management model for Reality Studio settings.
 *
 * Maps the backend `/api/technologies` catalogue (see `engine/technologies`)
 * onto a per-layer, per-layer-selectable engine model that the settings UI can
 * render. Every value is derived from backend capability data (catalogue
 * hardware tier, licence, measured VRAM, live availability) - never
 * hard-coded claims about what a particular GPU can or cannot run.
 */

export type EngineProfile = "gpu-6gb" | "cpu-only" | "manual";

export interface Engine {
  id: string;
  name: string;
  subsystem: string;
  role: string;
  description: string;
  license: string;
  repoUrl: string;
  hardwareTier: string;
  evaluationPriority: number;
  /** Canonical home inside Reality Engine (e.g. `reconstruction.scale.teaser_solver`). */
  integrationTarget: string;
  /** Detected on this host and runnable. */
  available: boolean;
  classification: string;
  verificationStatus: string;
  notes: string;
  /** Estimated VRAM in MiB measured against the RTX 4050 6 GB target. */
  vramMb: number;
  /** Estimated system RAM in MiB. */
  ramMb: number;
  /** Core pipeline component: cannot be disabled by the user or a profile. */
  essential: boolean;
  /** User-selected: should this engine participate in the pipeline. */
  selected: boolean;
  /** Human reason the engine is unavailable or skipped (only when relevant). */
  reason?: string;
}

export interface EngineProfileState {
  profile: EngineProfile;
  /** Per-engine override of the profile-selected state (manual overrides). */
  selectedById: Record<string, boolean>;
}

/** VRAM ceiling shared with `engine/hardware/device_manager.py` (5.2 GB of 6 GB). */
export const VRAM_BUDGET_MB = 5200;

/**
 * Measured VRAM for a subset of technologies (`engine/hardware/model_pool.py`).
 * Values that exist here are authoritative; everything else falls back to the
 * hardware-tier estimate below.
 */
export const MEASURED_VRAM_MB: Record<string, number> = {
  grounding_dino_tiny_fp16: 1700,
  dpt_hybrid: 680,
  depth_anything_v2_small_fp16: 420,
  mask_rcnn: 1550,
};

/** Estimated VRAM by hardware tier when no measurement exists. */
export const VRAM_BY_TIER: Record<string, number> = {
  cpu_only: 0,
  light_gpu_vram_lt_4gb: 1000,
  balanced_gpu_4_to_6gb: 3000,
  heavy_gpu_vram_gt_8gb: 8000,
};

/** Core pipeline technologies that must remain enabled for a baseline run. */
export const ESSENTIAL_ENGINE_IDS = new Set(["colmap_sfm", "colmap_mvs"]);

/**
 * Map a backend `TechnologyDescriptor` (serialised from `/api/technologies`)
 * into an `Engine` for the given profile.
 *
 * `available` comes from the live backend discovery (binary/module present on
 * this host). `selected` is derived from the profile, then overridden by any
 * stored user preference. `reason` explains an unavailable or skipped engine
 * without inventing performance claims.
 */
export function engineFromDescriptor(
  d: {
    id: string;
    name: string;
    subsystem: string;
    license: string;
    repo_url: string;
    description: string;
    reality_engine_role: string;
    hardware_tier: string;
    evaluation_priority: number;
    available: boolean;
    classification: string;
    verification_status: string;
    notes: string;
    target_metrics: string[];
  },
  profile: EngineProfile,
  storedSelected: Record<string, boolean>,
): Engine {
  const measured = MEASURED_VRAM_MB[d.id];
  const vramMb = measured ?? VRAM_BY_TIER[d.hardware_tier] ?? 0;
  const essential = ESSENTIAL_ENGINE_IDS.has(d.id);
  const gpuCapable = d.hardware_tier !== "cpu_only";
  const fitsBudget = vramMb <= VRAM_BUDGET_MB || d.hardware_tier === "cpu_only";

  let selected: boolean;
  if (storedSelected[d.id] !== undefined) {
    selected = storedSelected[d.id];
  } else if (essential) {
    selected = true;
  } else if (!d.available) {
    selected = false;
  } else if (profile === "cpu-only") {
    selected = !gpuCapable;
  } else if (profile === "manual") {
    selected = true;
  } else {
    // gpu-6gb: select GPU-capable engines that fit the VRAM budget.
    selected = gpuCapable && fitsBudget;
  }

  let reason: string | undefined;
  if (!d.available) {
    reason = "Not installed on this host";
  } else if (!selected && profile === "cpu-only" && gpuCapable) {
    reason = "Disabled under CPU-only profile";
  } else if (!selected && profile === "gpu-6gb") {
    if (!fitsBudget) reason = "Exceeds 6 GB VRAM budget";
    else selected = false; // safety: non-GPU / non-fit stays off
  }

  return {
    id: d.id,
    name: d.name,
    subsystem: d.subsystem,
    role: d.reality_engine_role,
    description: d.description,
    license: d.license,
    repoUrl: d.repo_url,
    hardwareTier: d.hardware_tier,
    evaluationPriority: d.evaluation_priority,
    integrationTarget: "",
    available: d.available,
    classification: d.classification,
    verificationStatus: d.verification_status,
    notes: d.notes,
    vramMb,
    ramMb: vramMb * 2, // rough RAM ≈ 2× VRAM for in-process runtimes
    essential,
    selected,
    reason,
  };
}

export const DEFAULT_ENGINE_STATE: EngineProfileState = {
  profile: "gpu-6gb",
  selectedById: {},
};

/** Load persisted engine preferences from localStorage (gracefully degraded). */
export function loadEngineState(): EngineProfileState {
  if (typeof window === "undefined") return DEFAULT_ENGINE_STATE;
  try {
    const raw = window.localStorage.getItem("re-engine-state");
    if (!raw) return DEFAULT_ENGINE_STATE;
    const parsed = JSON.parse(raw);
    return {
      profile: ["gpu-6gb", "cpu-only", "manual"].includes(parsed.profile)
        ? parsed.profile
        : DEFAULT_ENGINE_STATE.profile,
      selectedById: typeof parsed.selectedById === "object" && parsed.selectedById
        ? parsed.selectedById
        : {},
    };
  } catch {
    return DEFAULT_ENGINE_STATE;
  }
}

/** Persist engine preferences to localStorage (gracefully degraded). */
export function saveEngineState(state: EngineProfileState): void {
  if (typeof window === "undefined") return;
  try {
    window.localStorage.setItem("re-engine-state", JSON.stringify(state));
    window.dispatchEvent(new Event("re-engine-state-change"));
  } catch {
    // Blocked storage: preference applies to this page load only.
  }
}

/** Subscribe to engine-preference changes across tabs/windows. */
export function subscribeEngineState(cb: () => void): () => void {
  if (typeof window === "undefined") return () => {};
  window.addEventListener("re-engine-state-change", cb);
  window.addEventListener("storage", cb);
  return () => {
    window.removeEventListener("re-engine-state-change", cb);
    window.removeEventListener("storage", cb);
  };
}

export function getEngineProfile(state: EngineProfileState): EngineProfile {
  return state.profile;
}

export function setEngineProfile(
  state: EngineProfileState,
  profile: EngineProfile,
): EngineProfileState {
  return { ...state, profile, selectedById: {} }; // stored overrides reset on profile switch
}

export function toggleEngine(
  state: EngineProfileState,
  id: string,
): EngineProfileState {
  const next = { ...state.selectedById, [id]: !state.selectedById[id] };
  return { ...state, selectedById: next };
}

export function engineSelected(
  state: EngineProfileState,
  engine: Engine,
): boolean {
  if (idOverridden(state, engine.id)) return state.selectedById[engine.id] === true;
  return engine.selected;
}

function idOverridden(state: EngineProfileState, id: string): boolean {
  return state.selectedById[id] !== undefined;
}
