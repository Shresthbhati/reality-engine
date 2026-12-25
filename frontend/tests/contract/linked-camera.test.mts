import { test } from "node:test";
import assert from "node:assert/strict";
import { createFocusLink, focusToMap, mapToFocus, type ViewFocus } from "../../src/lib/viewport/linked-camera.ts";

const near = (a: number, b: number, tol: number, what: string) => assert.ok(Math.abs(a - b) <= tol, `${what}: ${a} != ${b}`);
const angle = (a: number, b: number) => Math.abs(((a - b + 540) % 360) - 180);

test("a focus survives the trip to the map and back at every latitude", () => {
  const f: ViewFocus = { x: 120.5, z: -48.25, widthM: 35, bearingDeg: 350 };
  for (const lat of [0, 28.6, -60]) {
    const anchor = { lat, lon: 77.2, rotation_deg: 30 };
    const back = mapToFocus(focusToMap(f, anchor), anchor);
    near(back.x, f.x, 0.01, "x");
    near(back.z, f.z, 0.01, "z");
    near(back.widthM, f.widthM, 0.01, "width");
    assert.ok(angle(back.bearingDeg, f.bearingDeg) <= 0.01, `bearing at ${lat}: ${back.bearingDeg}`);
  }
});

test("world -z is north and +x east, turned clockwise by the anchor", () => {
  const at = (x: number, z: number, rotation_deg: number) =>
    focusToMap({ x, z, widthM: 10, bearingDeg: 0 }, { lat: 0, lon: 0, rotation_deg });
  assert.ok(at(0, -100, 0).lat > 0 && Math.abs(at(0, -100, 0).lon) < 1e-9);
  assert.ok(at(100, 0, 0).lon > 0 && Math.abs(at(100, 0, 0).lat) < 1e-9);
  // turned a quarter clockwise, what was north points east
  assert.ok(at(0, -100, 90).lon > 0 && Math.abs(at(0, -100, 90).lat) < 1e-9);
});

test("bearings wrap at 360 and longitudes at 180", () => {
  const anchor = { lat: 0, lon: 179.9999, rotation_deg: 20 };
  const map = focusToMap({ x: 100, z: 0, widthM: 10, bearingDeg: 350 }, anchor);
  near(map.bearingDeg, 10, 1e-9, "map bearing");
  assert.ok(map.lon < -179, `longitude ${map.lon}`);
  const back = mapToFocus(map, anchor);
  near(back.bearingDeg, 350, 1e-9, "view bearing");
  near(back.x, 100, 0.01, "x across the date line");
});

test("a pane that receives a focus does not send it back", () => {
  const link = createFocusLink();
  const got: string[] = [];
  const first: ViewFocus = { x: 1, z: 2, widthM: 10, bearingDeg: 359.999 };
  link.join("3d", () => got.push("3d"));
  const leave = link.join("plan", (f) => {
    got.push("plan");
    link.send("plan", { ...f, widthM: f.widthM * 2 }); // a pane that clamps and answers at once
  });
  link.join("map", () => got.push("map"));
  link.send("3d", first);
  assert.deepEqual(got, ["plan", "map"]);
  link.send("map", { ...first, bearingDeg: 0 }); // the same view reported later, within 1 cm and 0.01 degrees
  assert.deepEqual(got, ["plan", "map"]);
  leave();
  link.send("map", { ...first, x: 5 });
  assert.deepEqual(got, ["plan", "map", "3d"]);
});
