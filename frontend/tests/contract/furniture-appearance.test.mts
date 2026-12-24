import { test } from "node:test";
import assert from "node:assert/strict";
import { legendFor } from "../../src/lib/viewport/room-shell-model.ts";
import { furnitureRecord, furnitureSurfaces, parseMesh } from "../../src/lib/viewport/furniture-appearance.ts";

// GM04 order: corner i takes the high side of local axis a when bit a of i is set; axis 2 is the height
const FACES = [[0, 2, 3], [0, 3, 1], [4, 5, 7], [4, 7, 6], [0, 1, 5], [0, 5, 4], [2, 6, 7], [2, 7, 3], [0, 4, 6], [0, 6, 2], [1, 3, 7], [1, 7, 5]];

/** RESMSH01 bytes of one box 2 (along x) x 1 (deep) x 3 (high), standing along y or z. */
function mesh(up: "y" | "z"): ArrayBuffer {
  const verts = Array.from({ length: 8 }, (_, i) => {
    const [a, b, h] = [(i & 1) * 2, ((i >> 1) & 1) * 1, ((i >> 2) & 1) * 3];
    return up === "z" ? [a, b, h] : [a, h, -b];
  });
  const buf = new ArrayBuffer(20 + 8 * 24 + FACES.length * 12);
  new Uint8Array(buf).set(new TextEncoder().encode("RESMSH01"));
  const d = new DataView(buf);
  d.setUint32(8, 8, true);
  d.setUint32(12, FACES.length, true);
  verts.flat().forEach((v, i) => d.setFloat64(20 + i * 8, v, true));
  FACES.flat().forEach((v, i) => d.setUint32(20 + 8 * 24 + i * 4, v, true));
  return buf;
}

const world = (up: "y" | "z", geometryId = "g") => {
  const v = up === "z" ? [0, 0, 1] : [0, 1, 0];
  const texture = { uri: "artifact://" + "a".repeat(64), frame: { origin: [0, 0, 0], u_axis: [1, 0, 0], v_axis: v, u_range_m: [0, 2], v_range_m: [0, 3] } };
  return {
    entities: { e: { geometry_ids: ["g"], custom_properties: { furniture_appearance: {
      geometry_id: geometryId, parts: ["body"], faces: { "part0/y0": { texture }, "part0/z1": { texture: null } },
    } } } },
    geometries: { g: { data_uri: "artifact://" + "b".repeat(64) } },
  };
};

for (const up of ["y", "z"] as const) {
  test(`face part0/y0 is the two triangles of the front, with upright UVs (${up}-up)`, () => {
    const record = furnitureRecord(world(up), "e")!;
    assert.equal(record.meshUri, "artifact://" + "b".repeat(64));
    const s = furnitureSurfaces(parseMesh(mesh(up))!, record)!;
    assert.equal(s.plain.length, 12 * 9); // the whole mesh stays under the pictures: no hole where no photo looked
    assert.equal(s.textured.length, 1);
    const [face] = s.textured;
    assert.equal(face!.positions.length, 2 * 9);
    for (let i = 0; i < 6; i++) {
      const [x, y, z] = face!.positions.slice(i * 3, i * 3 + 3) as [number, number, number];
      const [depth, height] = up === "z" ? [y, z] : [-z, y];
      assert.equal(depth, 0); // axis y, low side of the box's own frame
      assert.deepEqual(face!.uvs.slice(i * 2, i * 2 + 2), [x / 2, height / 3]);
    }
  });
}

test("a record for another shape, or with other parts, or a broken mesh, is not drawn", () => {
  assert.equal(furnitureRecord(world("y", "old"), "e"), null);
  assert.equal(furnitureRecord(world("y"), "missing"), null);
  const record = furnitureRecord(world("y"), "e")!;
  assert.equal(furnitureSurfaces(parseMesh(mesh("y"))!, { ...record, parts: 2 }), null);
  assert.equal(parseMesh(new ArrayBuffer(4)), null);
  assert.equal(parseMesh(mesh("y").slice(0, 100)), null);
});

test("the legend says the photo lies on an estimated shape, in Real only", () => {
  const says = (mode: "solid" | "clay" | "xray" | "wireframe" | "confidence") =>
    legendFor(mode, false, true).some((l) => l.label === "Photo on an estimated shape");
  assert.deepEqual((["solid", "clay", "xray", "wireframe", "confidence"] as const).map(says), [true, false, false, false, false]);
});
