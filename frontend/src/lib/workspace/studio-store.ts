/**
 * One Studio store decides what is open (spec 36 §3 / UI02).
 *
 * A single reducer owns the Studio chrome state: mode (inspect/edit/review),
 * the one analysis drawer, the share/export sheet, the timeline, and the left
 * / right zone visibility. Everything else in SpatialWorkstation that used its
 * own boolean now flows through this store, so there is never more than one
 * drawer or sheet open at a time.
 */
import { create } from "zustand";

export type StudioMode = "inspect" | "edit" | "review";
export type DrawerTool =
  | "drawings"
  | "quantities"
  | "clash"
  | "life-safety"
  | "thermal"
  | "surface-quality"
  | "services"
  | "change"
  | null;
export type StudioSheet = "share" | "export" | null;

export interface StudioState {
  mode: StudioMode;
  drawer: DrawerTool;
  sheet: StudioSheet;
  timelineOpen: boolean;
  leftOpen: boolean;
  rightOpen: boolean;
}

export type StudioAction =
  | { type: "setMode"; mode: StudioMode }
  | { type: "openDrawer"; tool: Exclude<DrawerTool, null> }
  | { type: "closeDrawer" }
  | { type: "openSheet"; sheet: "share" | "export" }
  | { type: "closeSheet" }
  | { type: "toggleTimeline" };

export interface StudioReducerCtx {
  hasPendingReview: boolean;
}

export const initialStudioState: StudioState = {
  mode: "inspect",
  drawer: null,
  sheet: null,
  timelineOpen: false,
  leftOpen: true,
  rightOpen: true,
};

/** Pure reducer: one action, one next state. `review` only opens when a review
 *  is pending; entering review opens the timeline; opening a drawer replaces
 *  whatever drawer was open (exactly one at a time). */
export function studioReducer(s: StudioState, a: StudioAction, ctx: StudioReducerCtx): StudioState {
  switch (a.type) {
    case "setMode":
      if (a.mode === "review" && !ctx.hasPendingReview) return s;
      return { ...s, mode: a.mode, timelineOpen: a.mode === "review" ? true : s.timelineOpen };
    case "openDrawer":
      return { ...s, drawer: a.tool };
    case "closeDrawer":
      return { ...s, drawer: null };
    case "openSheet":
      return { ...s, sheet: a.sheet };
    case "closeSheet":
      return { ...s, sheet: null };
    case "toggleTimeline":
      return { ...s, timelineOpen: !s.timelineOpen };
  }
}

/** Read the studio-relevant query parameters once on load. Unknown values are
 *  ignored; only known modes and the timeline panel are honoured. */
export function studioStateFromQuery(q: URLSearchParams): Partial<StudioState> {
  const out: Partial<StudioState> = {};
  const mode = q.get("mode");
  if (mode === "inspect" || mode === "edit" || mode === "review") out.mode = mode;
  const panel = q.get("panel");
  if (panel === "timeline") out.timelineOpen = true;
  return out;
}

/** Zustand store wrapping the reducer. `dispatch` runs an action through the
 *  reducer with the supplied context (e.g. whether a review is pending). */
export function createStudioStore(ctx: StudioReducerCtx) {
  return create<StudioState & { dispatch: (a: StudioAction) => void }>((set) => ({
    ...initialStudioState,
    dispatch: (a) => set((s) => studioReducer(s, a, ctx)),
  }));
}

export const useStudioStore = createStudioStore({ hasPendingReview: false });
