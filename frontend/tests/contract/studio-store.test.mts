/**
 * Studio store (UI02): the reducer and query parser that decide what is open.
 */
import { test } from "node:test";
import assert from "node:assert/strict";
import { studioReducer, studioStateFromQuery, type StudioState } from "../../src/lib/workspace/studio-store.ts";

const base: StudioState = {
  mode: "inspect",
  drawer: null,
  sheet: null,
  timelineOpen: false,
  leftOpen: true,
  rightOpen: true,
};

const ctxNoReview: { hasPendingReview: boolean } = { hasPendingReview: false };
const ctxReview: { hasPendingReview: boolean } = { hasPendingReview: true };

test("opening clash while thermal is open leaves only clash", () => {
  const s = studioReducer({ ...base, drawer: "thermal" }, { type: "openDrawer", tool: "clash" }, ctxNoReview);
  assert.strictEqual(s.drawer, "clash");
});

test("opening a sheet keeps the drawer", () => {
  const s = studioReducer(
    { ...base, drawer: "quantities" },
    { type: "openSheet", sheet: "share" },
    ctxNoReview,
  );
  assert.strictEqual(s.drawer, "quantities");
  assert.strictEqual(s.sheet, "share");
});

test("setMode review without a pending review returns the same state", () => {
  const s = studioReducer(base, { type: "setMode", mode: "review" }, ctxNoReview);
  assert.strictEqual(s, base);
});

test("entering review opens the timeline", () => {
  const s = studioReducer(base, { type: "setMode", mode: "review" }, ctxReview);
  assert.strictEqual(s.mode, "review");
  assert.strictEqual(s.timelineOpen, true);
});

test("closeDrawer clears the drawer", () => {
  const s = studioReducer({ ...base, drawer: "clash" }, { type: "closeDrawer" }, ctxNoReview);
  assert.strictEqual(s.drawer, null);
});

test("toggleTimeline flips the timeline", () => {
  const s = studioReducer(base, { type: "toggleTimeline" }, ctxNoReview);
  assert.strictEqual(s.timelineOpen, true);
});

test("studioStateFromQuery maps known mode and timeline panel", () => {
  const out = studioStateFromQuery(new URLSearchParams("mode=review&panel=timeline"));
  assert.deepStrictEqual(out, { mode: "review", timelineOpen: true });
});

test("unknown query values are ignored", () => {
  const out = studioStateFromQuery(new URLSearchParams("mode=bogus&panel=foo&sheet=share"));
  assert.deepStrictEqual(out, {});
});

test("studioStateFromQuery mode only", () => {
  assert.deepStrictEqual(studioStateFromQuery(new URLSearchParams("mode=edit")), { mode: "edit" });
});
