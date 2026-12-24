/**
 * One store decides what is open in the Studio (36_UI_SPEC §3): one drawer,
 * one sheet, the timeline and the mode.
 */
import { create } from "zustand";

export type StudioMode = "inspect" | "edit" | "review";
const SPEC_TOOLS = ["drawings", "quantities", "clash", "life-safety", "thermal", "surface-quality", "services", "change"] as const;
// The last six have no home in the §4 drawer list; they stay here so those panels remain reachable.
export type DrawerTool = (typeof SPEC_TOOLS)[number] | "version-diff" | "quality" | "build" | "construction" | "query" | "evidence" | "evidence-plot" | null;
export type StudioSheet = "share" | "export" | null;
export interface StudioState { mode: StudioMode; drawer: DrawerTool; sheet: StudioSheet; timelineOpen: boolean; leftOpen: boolean; rightOpen: boolean }
export type StudioAction = { type: "setMode"; mode: StudioMode } | { type: "openDrawer"; tool: Exclude<DrawerTool, null> } | { type: "closeDrawer" } | { type: "openSheet"; sheet: "share" | "export" } | { type: "closeSheet" } | { type: "toggleTimeline" };
type Ctx = { hasPendingReview: boolean };

export function studioReducer(s: StudioState, a: StudioAction, ctx: Ctx): StudioState {
  switch (a.type) {
    case "setMode":
      if (a.mode !== "review") return { ...s, mode: a.mode };
      return ctx.hasPendingReview ? { ...s, mode: "review", timelineOpen: true } : s;
    case "openDrawer": return { ...s, drawer: a.tool };
    case "closeDrawer": return { ...s, drawer: null };
    case "openSheet": return { ...s, sheet: a.sheet };
    case "closeSheet": return { ...s, sheet: null };
    case "toggleTimeline": return { ...s, timelineOpen: !s.timelineOpen };
  }
}

export function studioStateFromQuery(q: URLSearchParams): Partial<StudioState> {
  const out: Partial<StudioState> = {};
  const mode = q.get("mode");
  if (mode === "inspect" || mode === "edit" || mode === "review") out.mode = mode;
  const panel = q.get("panel");
  const tool = SPEC_TOOLS.find((t) => t === panel);
  if (panel === "timeline") out.timelineOpen = true;
  else if (tool) out.drawer = tool;
  return out;
}

export const useStudioStore = create<StudioState & { dispatch: (a: StudioAction, ctx?: Ctx) => void }>()((set) => ({
  mode: "inspect", drawer: null, sheet: null, timelineOpen: false, leftOpen: true, rightOpen: true,
  dispatch: (a, ctx = { hasPendingReview: false }) => set((s) => studioReducer(s, a, ctx)),
}));
