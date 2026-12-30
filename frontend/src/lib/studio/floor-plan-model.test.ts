import { describe, it, expect } from "vitest";
import { buildFloorPlan, classifyPlanKind, extractXzPolygon } from "@/lib/studio/floor-plan-model";
import type { WorldIR, Entity } from "@/types/worldir";

function entity(id: string, overrides: Partial<Entity> = {}): Entity {
  return {
    id,
    type: "other",
    geometry_ids: [],
    ...overrides,
  };
}

describe("classifyPlanKind", () => {
  it("classifies rooms, walls, doors, windows, furniture", () => {
    expect(classifyPlanKind(entity("r", { type: "room" }))).toBe("room");
    expect(classifyPlanKind(entity("w", { type: "wall" }))).toBe("wall");
    expect(classifyPlanKind(entity("d", { type: "door" }))).toBe("door");
    expect(classifyPlanKind(entity("wi", { type: "window" }))).toBe("window");
    expect(classifyPlanKind(entity("f", { type: "object", semantic_labels: ["furniture_candidate"] }))).toBe("furniture");
  });

  it("returns null for building/storey/ceiling", () => {
    expect(classifyPlanKind(entity("b", { type: "building" }))).toBeNull();
    expect(classifyPlanKind(entity("s", { type: "storey" }))).toBeNull();
    expect(classifyPlanKind(entity("c", { type: "ceiling" }))).toBeNull();
  });
});

describe("extractXzPolygon", () => {
  it("parses [x,y,z] triples", () => {
    const p = extractXzPolygon([[0, 0, 0], [1, 0, 0], [1, 0, 1]]);
    expect(p).toEqual([[0, 0], [1, 0], [1, 1]]);
  });

  it("parses [x,z] pairs", () => {
    const p = extractXzPolygon([[0, 0], [1, 0], [1, 1]]);
    expect(p).toEqual([[0, 0], [1, 0], [1, 1]]);
  });

  it("returns null for fewer than 3 points", () => {
    expect(extractXzPolygon([[0, 0, 0], [1, 0, 0]])).toBeNull();
    expect(extractXzPolygon([])).toBeNull();
  });

  it("returns null for non-finite values", () => {
    expect(extractXzPolygon([[0, 0, 0], [NaN, 0, 0], [1, 0, 0]])).toBeNull();
  });
});

describe("buildFloorPlan", () => {
  const baseWorld: WorldIR = {
    id: "w1",
    name: "Test",
    entities: {},
    geometries: {},
  };

  it("returns empty for no entities", () => {
    const d = buildFloorPlan(baseWorld);
    expect(d.items).toEqual([]);
    expect(d.bounds).toBeNull();
    expect(d.storeys).toEqual([]);
    expect(d.unknownFootprintCount).toBe(0);
  });

  it("builds plan from footprint polygons", () => {
    const world: WorldIR = {
      ...baseWorld,
      entities: {
        r1: entity("r1", {
          type: "room",
          custom_properties: { footprint_polygon_xyz_m: [[0, 0, 0], [4, 0, 0], [4, 0, 3], [0, 0, 3]] },
          geometry_ids: [],
        }),
      },
    };
    const d = buildFloorPlan(world);
    expect(d.items.length).toBe(1);
    expect(d.items[0].kind).toBe("room");
    expect(d.items[0].label).toBe("r1");
    expect(d.bounds).toEqual({ minX: 0, maxX: 4, minZ: 0, maxZ: 3 });
  });

  it("falls back to geometry bounds AABB", () => {
    const world: WorldIR = {
      ...baseWorld,
      entities: {
        w1: entity("w1", { type: "wall", geometry_ids: ["g1"] }),
      },
      geometries: {
        g1: { id: "g1", type: "wall", bounds_min: { x: 0, y: 0, z: 0 }, bounds_max: { x: 5, y: 3, z: 0.2 } },
      },
    };
    const d = buildFloorPlan(world);
    expect(d.items.length).toBe(1);
    expect(d.items[0].isBoundingBoxOnly).toBe(true);
    expect(d.bounds).toEqual({ minX: 0, maxX: 5, minZ: 0, maxZ: 0.2 });
  });

  it("counts unknown footprints", () => {
    const world: WorldIR = {
      ...baseWorld,
      entities: {
        e1: entity("e1", { type: "wall", geometry_ids: [] }),
      },
    };
    const d = buildFloorPlan(world);
    expect(d.items.length).toBe(0);
    expect(d.unknownFootprintCount).toBe(1);
  });

  it("filters by active storey", () => {
    const world: WorldIR = {
      ...baseWorld,
      entities: {
        s1: entity("s1", { type: "storey", name: "Ground" }),
        r1: entity("r1", { type: "room", parent_id: "s1", custom_properties: { footprint_polygon_xyz_m: [[0, 0, 0], [1, 0, 0], [1, 1, 0]] } }),
        r2: entity("r2", { type: "room", parent_id: "s2", custom_properties: { footprint_polygon_xyz_m: [[0, 0, 0], [1, 0, 0], [1, 1, 0]] } }),
        s2: entity("s2", { type: "storey", name: "First" }),
      },
    };
    const d = buildFloorPlan(world, "s1");
    expect(d.items.length).toBe(1);
    expect(d.items[0].id).toBe("r1");
    expect(d.storeys.length).toBe(2);
  });

  it("marks low-confidence items uncertain", () => {
    const world: WorldIR = {
      ...baseWorld,
      entities: {
        r1: entity("r1", {
          type: "room",
          confidence: 0.3,
          custom_properties: { footprint_polygon_xyz_m: [[0, 0, 0], [1, 0, 0], [1, 1, 0]] },
        }),
      },
    };
    const d = buildFloorPlan(world);
    expect(d.items[0].uncertain).toBe(true);
    expect(d.items[0].confidence).toBe(0.3);
  });
});
