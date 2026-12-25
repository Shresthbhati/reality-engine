/**
 * Persistent per-world workspace state (Phase 13).
 *
 * Safely stores and restores viewMode, storey filter, panel states, and
 * selectedEntityId (only if the entity still exists in the active WorldIR).
 */
export type WorkspaceViewMode = "3d" | "plan" | "split" | "map" | "map3d";

export interface WorkspacePrefs {
  viewMode: WorkspaceViewMode;
  selectedStoreyId: string | null;
  selectedEntityId: string | null;
  navOpen: boolean;
  inspectorOpen: boolean;
}

const VALID_MODES = new Set<WorkspaceViewMode>(["3d", "plan", "split", "map", "map3d"]);

function storageKey(worldId: string): string {
  return `reality-studio:workspace:${worldId}`;
}

export function sanitizeRestoredPrefs(
  raw: Partial<WorkspacePrefs> | null | undefined,
  existingEntityIds: ReadonlySet<string>,
): WorkspacePrefs {
  const viewMode: WorkspaceViewMode =
    raw?.viewMode && VALID_MODES.has(raw.viewMode) ? raw.viewMode : "3d";
  const selectedEntityId =
    typeof raw?.selectedEntityId === "string" && existingEntityIds.has(raw.selectedEntityId)
      ? raw.selectedEntityId
      : null;
  const selectedStoreyId =
    typeof raw?.selectedStoreyId === "string" && existingEntityIds.has(raw.selectedStoreyId)
      ? raw.selectedStoreyId
      : null;
  return {
    viewMode,
    selectedStoreyId,
    selectedEntityId,
    navOpen: typeof raw?.navOpen === "boolean" ? raw.navOpen : true,
    inspectorOpen: typeof raw?.inspectorOpen === "boolean" ? raw.inspectorOpen : true,
  };
}

export function loadWorkspacePrefs(
  worldId: string,
  existingEntityIds: ReadonlySet<string>,
): WorkspacePrefs {
  if (typeof window === "undefined" || !worldId) {
    return sanitizeRestoredPrefs(null, existingEntityIds);
  }
  try {
    const raw = window.localStorage.getItem(storageKey(worldId));
    if (!raw) return sanitizeRestoredPrefs(null, existingEntityIds);
    return sanitizeRestoredPrefs(JSON.parse(raw) as Partial<WorkspacePrefs>, existingEntityIds);
  } catch {
    return sanitizeRestoredPrefs(null, existingEntityIds);
  }
}

export function saveWorkspacePrefs(worldId: string, prefs: WorkspacePrefs): void {
  if (typeof window === "undefined" || !worldId) return;
  try {
    window.localStorage.setItem(storageKey(worldId), JSON.stringify(prefs));
  } catch {
    // ignore storage quota/privacy errors
  }
}
