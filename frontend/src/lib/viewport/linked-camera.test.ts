import { describe, it, expect } from "vitest";
import { focusToMap, mapToFocus, sameView, type ViewFocus } from "@/lib/viewport/linked-camera";
import type { Anchor } from "@/lib/sites/compose-model";

describe("linked-camera focus conversions", () => {
  const anchor: Anchor = { lat: 52.52, lon: 13.405, rotation_deg: 0 };

  it("focusToMap converts plan metres to lat/lon", () => {
    const m = focusToMap({ x: 0, z: 0, widthM: 10, bearingDeg: 0 }, anchor);
    expect(m.lat).toBeCloseTo(anchor.lat, 6);
    expect(m.lon).toBeCloseTo(anchor.lon, 6);
    expect(m.widthM).toBe(10);
    expect(m.bearingDeg).toBe(0);
  });

  it("focusToMap respects rotation", () => {
    const m = focusToMap({ x: 100, z: 0, widthM: 10, bearingDeg: 0 }, { ...anchor, rotation_deg: 90 });
    // +x rotated 90 deg clockwise -> points south
    expect(m.lat).toBeLessThan(anchor.lat);
  });

  it("mapToFocus is the inverse of focusToMap", () => {
    const f: ViewFocus = { x: 123, z: -45, widthM: 20, bearingDeg: 15 };
    const m = focusToMap(f, anchor);
    const back = mapToFocus(m, anchor);
    expect(back.x).toBeCloseTo(f.x, 4);
    expect(back.z).toBeCloseTo(f.z, 4);
    expect(back.widthM).toBeCloseTo(f.widthM, 4);
  });

  it("sameView tolerance", () => {
    const a: ViewFocus = { x: 0, z: 0, widthM: 10, bearingDeg: 0 };
    const b: ViewFocus = { x: 0.005, z: -0.005, widthM: 10.005, bearingDeg: 0.005 };
    expect(sameView(a, b)).toBe(true);
    const c: ViewFocus = { x: 1, z: 0, widthM: 10, bearingDeg: 0 };
    expect(sameView(a, c)).toBe(false);
  });
});
