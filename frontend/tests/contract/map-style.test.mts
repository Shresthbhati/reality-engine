import test from "node:test";
import assert from "node:assert/strict";
import {
  DEFAULT_MAP_STYLE_URL,
  httpsOnly,
  mapFailureNeedsPlainBackground,
  outlineBounds,
  resolveMapConfig,
  tilesUnavailable,
} from "../../src/lib/map/map-style.ts";

const TILES = "https://tiles.example.test/{z}/{x}/{y}.jpg";

const collect = () => {
  const warnings: string[] = [];
  return { warnings, warn: (m: string) => warnings.push(m) };
};

test("default style is used, with no satellite and no warning", () => {
  const { warnings, warn } = collect();
  assert.deepEqual(resolveMapConfig({}, warn), { styleUrl: DEFAULT_MAP_STYLE_URL, styleProblem: null, satellite: null });
  assert.equal(DEFAULT_MAP_STYLE_URL, "https://tiles.openfreemap.org/styles/liberty");
  assert.equal(warnings.length, 0);
});

test("an https style override wins", () => {
  const { warnings, warn } = collect();
  const url = "https://maps.example.test/style.json";
  assert.equal(resolveMapConfig({ styleUrl: url }, warn).styleUrl, url);
  assert.equal(warnings.length, 0);
});

test("anything that is not https is refused", () => {
  for (const bad of ["http://maps.example.test/s.json", "//maps.example.test/s.json", "/s.json", "data:application/json,{}", "ftp://x.test", "nonsense", ""]) {
    assert.equal(httpsOnly(bad), null, bad);
  }
  assert.equal(httpsOnly(TILES), TILES);

  const sat = collect();
  const config = resolveMapConfig({ satelliteUrl: "http://tiles.example.test/{z}/{x}/{y}", satelliteAttribution: "Example" }, sat.warn);
  assert.equal(config.satellite, null);
  assert.equal(sat.warnings.length, 1);
});

test("a refused style override never falls back to the public provider", () => {
  for (const bad of ["http://maps.example.test/s.json", "nonsense"]) {
    const { warnings, warn } = collect();
    const config = resolveMapConfig({ styleUrl: bad }, warn);
    assert.equal(config.styleUrl, null, bad);
    assert.match(config.styleProblem ?? "", /NEXT_PUBLIC_MAP_STYLE_URL/);
    assert.equal(warnings.length, 1);
  }
  for (const unset of [undefined, "", "   "]) {
    assert.equal(resolveMapConfig({ styleUrl: unset }, () => assert.fail("no warning expected")).styleUrl, DEFAULT_MAP_STYLE_URL);
  }
});

test("tiles count as unavailable when every finished request failed", () => {
  assert.equal(tilesUnavailable({ requested: 6, succeeded: 0, aborted: 0 }), true);
  // A small map at low zoom asks for a single tile; losing it is a total failure.
  assert.equal(tilesUnavailable({ requested: 1, succeeded: 0, aborted: 0 }), true);
  // One missing tile among others that arrived is not an outage.
  assert.equal(tilesUnavailable({ requested: 6, succeeded: 5, aborted: 0 }), false);
  assert.equal(tilesUnavailable({ requested: 6, succeeded: 1, aborted: 0 }), false);
  // Tiles cancelled by moving the map did not fail.
  assert.equal(tilesUnavailable({ requested: 1, succeeded: 0, aborted: 1 }), false);
  assert.equal(tilesUnavailable({ requested: 6, succeeded: 0, aborted: 6 }), false);
  assert.equal(tilesUnavailable({ requested: 0, succeeded: 0, aborted: 0 }), false);
});

test("satellite appears only when both variables are set", () => {
  const both = collect();
  assert.deepEqual(resolveMapConfig({ satelliteUrl: TILES, satelliteAttribution: "© Example" }, both.warn).satellite, {
    tiles: TILES,
    attribution: "© Example",
  });
  assert.equal(both.warnings.length, 0);

  for (const env of [{ satelliteUrl: TILES }, { satelliteAttribution: "© Example" }, { satelliteUrl: TILES, satelliteAttribution: "  " }]) {
    const one = collect();
    assert.equal(resolveMapConfig(env, one.warn).satellite, null);
    assert.equal(one.warnings.length, 1, JSON.stringify(env));
  }
});

test("only a failure before the style has loaded switches to the plain background", () => {
  assert.equal(mapFailureNeedsPlainBackground(false), true);
  // A single missing tile must not throw away a map that is already drawn.
  assert.equal(mapFailureNeedsPlainBackground(true), false);
});

test("outline bounds cover every ring, and an empty outline has none", () => {
  const outline = (coordinates: number[][][]) => ({
    type: "Feature" as const,
    geometry: { type: "Polygon" as const, coordinates },
    properties: { anchor_lat: 0, anchor_lon: 0, altitude_m: 0, heading_deg: 0, crs: "EPSG:4326", source: "test" },
  });
  assert.deepEqual(outlineBounds(outline([[[2, 5], [4, 3], [3, 9], [2, 5]]])), [[2, 3], [4, 9]]);
  assert.equal(outlineBounds(outline([])), null);
});
