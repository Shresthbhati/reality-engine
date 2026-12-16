import test from "node:test";
import assert from "node:assert/strict";

import {
  engineFromDescriptor,
  loadEngineState,
  saveEngineState,
  type EngineProfileState,
} from "../../src/lib/studio/engine-model.ts";

const baseDescriptor = (overrides: Record<string, unknown> = {}) => ({
  id: "test_engine",
  name: "Test Engine",
  subsystem: "visual_perception",
  license: "Apache-2.0",
  repo_url: "https://github.com/example/test_engine",
  description: "A test engine.",
  reality_engine_role: "Test role.",
  hardware_tier: "balanced_gpu_4_to_6gb",
  evaluation_priority: 2,
  available: true,
  classification: "native_executed",
  verification_status: "implemented",
  notes: "",
  target_metrics: ["latency_ms"],
  ...overrides,
});

test("engineFromDescriptor maps descriptor fields", () => {
  const eng = engineFromDescriptor(baseDescriptor(), "gpu-6gb", {});
  assert.equal(eng.id, "test_engine");
  assert.equal(eng.name, "Test Engine");
  assert.equal(eng.available, true);
  assert.equal(eng.essential, false);
  assert.equal(eng.vramMb, 3000); // BALANCED_GPU estimate
});

test("cpu-only profile selects only CPU engines and deselects GPU engines", () => {
  const gpuEng = engineFromDescriptor(
    { ...baseDescriptor(), id: "gpu_engine", hardware_tier: "balanced_gpu_4_to_6gb" },
    "cpu-only",
    {},
  );
  assert.equal(gpuEng.selected, false);
  assert.equal(gpuEng.reason, "Disabled under CPU-only profile");

  const cpuEng = engineFromDescriptor(
    { ...baseDescriptor(), id: "cpu_engine", hardware_tier: "cpu_only" },
    "cpu-only",
    {},
  );
  assert.equal(cpuEng.selected, true);
});

test("gpu-6gb profile selects in-budget GPU engines and excludes over-budget engines", () => {
  const inBudget = engineFromDescriptor(
    { ...baseDescriptor(), id: "light_gpu", hardware_tier: "light_gpu_vram_lt_4gb" },
    "gpu-6gb",
    {},
  );
  assert.equal(inBudget.selected, true);

  const overBudget = engineFromDescriptor(
    { ...baseDescriptor(), id: "heavy_gpu", hardware_tier: "heavy_gpu_vram_gt_8gb" },
    "gpu-6gb",
    {},
  );
  assert.equal(overBudget.selected, false);
  assert.equal(overBudget.reason, "Exceeds 6 GB VRAM budget");
});

test("unavailable engine is never selected regardless of profile", () => {
  const eng = engineFromDescriptor(
    { ...baseDescriptor(), id: "unavail", available: false },
    "gpu-6gb",
    {},
  );
  assert.equal(eng.available, false);
  assert.equal(eng.selected, false);
  assert.equal(eng.reason, "Not installed on this host");
});

test("essential engine is always selected even under cpu-only", () => {
  const eng = engineFromDescriptor(
    { ...baseDescriptor(), id: "colmap_sfm", hardware_tier: "cpu_only" },
    "cpu-only",
    {},
  );
  assert.equal(eng.essential, true);
  assert.equal(eng.selected, true);
});

test("stored user preference overrides profile selection", () => {
  const eng = engineFromDescriptor(
    { ...baseDescriptor(), id: "opt_gpu", hardware_tier: "balanced_gpu_4_to_6gb" },
    "gpu-6gb",
    { opt_gpu: false },
  );
  assert.equal(eng.selected, false);

  const forcedOn = engineFromDescriptor(
    { ...baseDescriptor(), id: "opt_cpu", hardware_tier: "cpu_only" },
    "cpu-only",
    { opt_cpu: true },
  );
  assert.equal(forcedOn.selected, true);
});

test("saveEngineState/loadEngineState round-trips profile and per-engine overrides", () => {
  if (typeof window === "undefined") return;
  const state: EngineProfileState = { profile: "cpu-only", selectedById: { a: true, b: false } };
  saveEngineState(state);
  const loaded = loadEngineState();
  assert.equal(loaded.profile, "cpu-only");
  assert.equal(loaded.selectedById.a, true);
  assert.equal(loaded.selectedById.b, false);
});
