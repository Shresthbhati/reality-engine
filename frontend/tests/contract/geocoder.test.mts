/**
 * GE03 address search: no built-in service, https only, a result is only a position and a label.
 *
 * Run with: npm run test:contract
 */
import { test } from "node:test";
import assert from "node:assert/strict";

import { geocoderAddress, parsePlaces, searchUrl } from "../../src/lib/map/geocoder.ts";

test("no setting, or one that is not https, means no search box", () => {
  assert.equal(geocoderAddress(undefined), null);
  assert.equal(geocoderAddress("  "), null);
  assert.equal(geocoderAddress("http://geo.example/search"), null);
  assert.equal(geocoderAddress("/search"), null);
  assert.equal(geocoderAddress("https://geo.example/search?format=geojson"), "https://geo.example/search?format=geojson");
});

test("the typed text goes into q and keeps the setting's own parameters", () => {
  const url = new URL(searchUrl("https://geo.example/search?format=geojson", "12 Hill Road & 3"));
  assert.equal(url.searchParams.get("format"), "geojson");
  assert.equal(url.searchParams.get("q"), "12 Hill Road & 3");
});

test("only points with a real position and a name are offered", () => {
  const point = (lon: unknown, lat: unknown, properties: object) => ({ geometry: { type: "Point", coordinates: [lon, lat] }, properties });
  const got = parsePlaces({
    features: [
      point(77.5, 12.5, { display_name: "A" }),
      point(77, 12, { label: "B" }),
      point(77, 12, { name: "C" }),
      point(77, 12, {}),
      point(500, 12, { name: "off the globe" }),
      point("x", 12, { name: "not a number" }),
      { geometry: { type: "Polygon", coordinates: [] }, properties: { name: "area" } },
    ],
  });
  assert.deepEqual(got.map((p) => p.label), ["A", "B", "C"]);
  assert.deepEqual(got[0], { label: "A", lat: 12.5, lon: 77.5 });
  assert.throws(() => parsePlaces({ error: "nope" }));
});
