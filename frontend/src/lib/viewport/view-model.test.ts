import { describe, it, expect } from "vitest";
import {
  orthoFrustum,
  dollyForFov,
  axisGizmo,
  parseHexColor,
  upAxisOf,
  baseToCentre,
  centroid,
  nearestCenter,
  cutawayHides,
  niceScale,
  formatMeters,
} from "@/lib/viewport/view-model";
import type { WorldIR } from "@/types/worldir";

describe("view-model pure functions", () => {
  describe("orthoFrustum", () => {
    it("centers and margins bounds", () => {
      const f = orthoFrustum({ w: 10, h: 20 }, 1, 1.1);
      expect(f.left).toBe(-11);
      expect(f.right).toBe(11);
      expect(f.top).toBe(11);
      expect(f.bottom).toBe(-11);
    });

    it("aspect widens the window", () => {
      const f = orthoFrustum({ w: 10, h: 20 }, 2, 1);
      expect(f.left).toBe(-20);
      expect(f.right).toBe(20);
    });
  });

  describe("dollyForFov", () => {
    it("wider FOV needs less distance for same framing", () => {
      const d = dollyForFov(10, 50, 100);
      expect(d).toBeGreaterThan(0);
      expect(d).toBeLessThan(10); // wider FOV: get closer
    });
  });

  describe("axisGizmo", () => {
    it("projects unit axes to screen directions", () => {
      const g = axisGizmo([1, 0, 0], [0, 1, 0]);
      expect(g.x).toEqual([1, 0]);
      expect(g.y).toEqual([0, 1]);
      expect(g.z).toEqual([0, 0]);
    });
  });

  describe("parseHexColor", () => {
    it("parses 6-digit hex", () => {
      expect(parseHexColor("#ff0000")).toEqual([255, 0, 0]);
      expect(parseHexColor("#00ff00")).toEqual([0, 255, 0]);
      expect(parseHexColor("#0000ff")).toEqual([0, 0, 255]);
    });

    it("parses 3-digit hex", () => {
      expect(parseHexColor("#f00")).toEqual([255, 0, 0]);
    });

    it("returns null for invalid", () => {
      expect(parseHexColor("not-a-color")).toBe(null);
      expect(parseHexColor(null)).toBe(null);
      expect(parseHexColor("#ggg")).toBe(null);
    });
  });

  describe("upAxisOf", () => {
    it("detects Z-up from compiled_from.up", () => {
      const world = { metadata: { compiled_from: { up: [0, 0, 1] } } };
      expect(upAxisOf(world as unknown as WorldIR)).toBe("z");
    });

    it("defaults to Y-up", () => {
      expect(upAxisOf(null)).toBe("y");
      expect(upAxisOf({} as unknown as WorldIR)).toBe("y");
    });
  });

  describe("baseToCentre", () => {
    it("returns half height along up axis for catalogue items", () => {
      const world = {
        entities: { e1: { geometry_ids: ["geom-cat-1"] } },
        geometries: { "geom-cat-1": { bounds_min: { x: 0, y: 0, z: 0 }, bounds_max: { x: 1, y: 2, z: 1 } } },
        metadata: { compiled_from: { up: [0, 0, 1] } },
      } as unknown as WorldIR;
      expect(baseToCentre(world, "e1")).toEqual([0, 0, 0.5]); // z extent 1 / 2 along Z-up axis
    });

    it("returns zero for non-catalogue items", () => {
      const world = { entities: { e1: { geometry_ids: ["geom-1"] } } } as unknown as WorldIR;
      expect(baseToCentre(world, "e1")).toEqual([0, 0, 0]);
    });
  });

  describe("centroid", () => {
    it("averages positions", () => {
      expect(centroid([0, 0, 0, 2, 0, 0, 0, 2, 0])).toEqual([2 / 3, 2 / 3, 0]);
      expect(centroid([])).toEqual([0, 0, 0]);
    });
  });

  describe("nearestCenter", () => {
    it("picks closest center in plan", () => {
      const c = nearestCenter([1, 0, 0], [[0, 0, 0], [10, 0, 0]]);
      expect(c).toEqual([0, 0, 0]);
    });
  });

  describe("cutawayHides", () => {
    it("hides ceilings always", () => {
      expect(cutawayHides("ceiling", [0, 0, 0], [0, 0, 0], [0, 10, 0])).toBe(true);
    });

    it("hides camera-side walls", () => {
      // wall centre to the +x of room centre, camera also to +x -> same side -> hide
      expect(cutawayHides("wall", [5, 0, 0], [0, 0, 0], [10, 0, 0])).toBe(true);
      // camera to -x -> opposite side -> don't hide
      expect(cutawayHides("wall", [5, 0, 0], [0, 0, 0], [-10, 0, 0])).toBe(false);
    });

    it("never hides floors/furniture", () => {
      expect(cutawayHides("floor", [0, 0, 0], [0, 0, 0], [0, 10, 0])).toBe(false);
    });
  });

  describe("niceScale", () => {
    it("picks a 1/2/5 bar that fits", () => {
      const s = niceScale(0.1, 100); // 10 m wide bar max
      expect(s).not.toBeNull();
      if (s) {
        expect(s.meters).toBe(10);
        expect(s.px).toBeLessThanOrEqual(100);
      }
    });

    it("returns null for bad input", () => {
      expect(niceScale(0, 100)).toBe(null);
      expect(niceScale(0.1, 0)).toBe(null);
    });
  });

  describe("formatMeters", () => {
    it("formats metres, cm, mm", () => {
      expect(formatMeters(1.5)).toBe("1.5 m");
      expect(formatMeters(0.5)).toBe("50 cm");
      expect(formatMeters(0.005)).toBe("5 mm");
    });
  });
});
