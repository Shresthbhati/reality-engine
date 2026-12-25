import { test } from "node:test";
import { readFileSync } from "node:fs";
import assert from "node:assert/strict";
import { studioReducer, studioStateFromQuery, useStudioStore, type StudioState } from "../../src/lib/workspace/studio-store.ts";

const base: StudioState = { mode: "inspect", drawer: null, sheet: null, timelineOpen: false, leftOpen: true, rightOpen: true };
const ctx = { hasPendingReview: false };

test("one drawer: opening clash while thermal is open leaves only clash", () => {
  const thermal = studioReducer(base, { type: "openDrawer", tool: "thermal" }, ctx);
  assert.equal(studioReducer(thermal, { type: "openDrawer", tool: "clash" }, ctx).drawer, "clash");
  assert.equal(studioReducer(thermal, { type: "closeDrawer" }, ctx).drawer, null);
});

test("a sheet keeps the drawer, and closing it keeps the drawer too", () => {
  const open = studioReducer({ ...base, drawer: "clash" }, { type: "openSheet", sheet: "export" }, ctx);
  assert.deepEqual([open.drawer, open.sheet], ["clash", "export"]);
  const closed = studioReducer(open, { type: "closeSheet" }, ctx);
  assert.deepEqual([closed.drawer, closed.sheet], ["clash", null]);
});

test("review needs a pending review, and opens the timeline", () => {
  assert.equal(studioReducer(base, { type: "setMode", mode: "review" }, ctx), base);
  const review = studioReducer(base, { type: "setMode", mode: "review" }, { hasPendingReview: true });
  assert.deepEqual([review.mode, review.timelineOpen], ["review", true]);
});

test("the timeline toggles", () => {
  const on = studioReducer(base, { type: "toggleTimeline" }, ctx);
  assert.equal(on.timelineOpen, true);
  assert.equal(studioReducer(on, { type: "toggleTimeline" }, ctx).timelineOpen, false);
});

test("query parameters are read and unknown values ignored", () => {
  assert.deepEqual(studioStateFromQuery(new URLSearchParams("mode=review&panel=timeline")), { mode: "review", timelineOpen: true });
  assert.deepEqual(studioStateFromQuery(new URLSearchParams("panel=clash")), { drawer: "clash" });
  assert.deepEqual(studioStateFromQuery(new URLSearchParams("mode=nope&panel=nope&x=1")), {});
});

test("the store dispatches through the reducer and resets to closed", () => {
  useStudioStore.getState().dispatch({ type: "openDrawer", tool: "quality" });
  assert.equal(useStudioStore.getState().drawer, "quality");
  useStudioStore.setState(useStudioStore.getInitialState());
  assert.equal(useStudioStore.getState().drawer, null);
});

test("inventory: the Evidence plot is a drawer tool, listed in Actions and rendered with MapPlotView", () => {
  const src = (p: string) => readFileSync(new URL(`../../src/${p}`, import.meta.url), "utf8");
  assert.match(src("components/workspace/ActionsMenu.tsx"), /label: "Evidence plot"/);
  assert.match(src("components/workspace/SpatialWorkstation.tsx"), /onEvidencePlot=\{[^\n]*tool: "evidence-plot"/);
  assert.match(src("components/workspace/SpatialWorkstation.tsx"), /<AnalyzeDrawer tool="evidence-plot" title="Evidence plot">\s*<div[^>]*>\s*<MapPlotView/);
});

test("the export dialog hands focus back to the Export button however it is closed", () => {
  const panel = readFileSync(new URL("../../src/components/workspace/ExportPanel.tsx", import.meta.url), "utf8");
  // on unmount, so X, Escape, the store and the command palette all pass through it
  assert.match(panel, /return \(\) => document\.querySelector<HTMLElement>\('button\[aria-label="Export"\]'\)\?\.focus\(\);/);
});
