/**
 * Focused GE03 contract tests for `geocoder.ts` and `AddressSearch.tsx`.
 *
 * Verifies every BUILD_SPEC §17b GE03 rule:
 * - Hidden / disabled when NEXT_PUBLIC_GEOCODER_URL is unset or non-https
 * - Sends query only on form submit (never keystroke autocomplete)
 * - Shows geocoder host to the user
 * - fetch uses referrerPolicy: "no-referrer"
 * - Request timeout handled cleanly (AbortSignal.timeout + finally resets busy)
 * - Picked result marked unsaved with source geocoder and accuracy unknown
 * - Pure geocoder edge cases (non-finite coords, whitespace labels, no invented accuracy)
 *
 * Run with: npm run test:contract
 */
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";

import { geocoderAddress, parsePlaces, searchUrl } from "../../src/lib/map/geocoder.ts";

const componentPath = resolve(import.meta.dirname, "../../src/components/map/AddressSearch.tsx");
const componentSource = readFileSync(componentPath, "utf8");

test("GE03 geocoder: trims valid https URL and rejects non-https schemes", () => {
  assert.equal(geocoderAddress("  https://geo.example/search?format=geojson  "), "https://geo.example/search?format=geojson");
  assert.equal(geocoderAddress("http://geo.example/search"), null);
  assert.equal(geocoderAddress("ftp://geo.example/search"), null);
  assert.equal(geocoderAddress("javascript:alert(1)"), null);
  assert.equal(geocoderAddress("not a url"), null);
  assert.equal(geocoderAddress(""), null);
  assert.equal(geocoderAddress("   "), null);
  assert.equal(geocoderAddress(undefined), null);
});

test("GE03 geocoder: searchUrl replaces prior q while keeping other query params", () => {
  const url = new URL(searchUrl("https://geo.example/search?format=geojson&limit=5&q=old", "221B Baker St"));
  assert.equal(url.searchParams.get("format"), "geojson");
  assert.equal(url.searchParams.get("limit"), "5");
  assert.equal(url.searchParams.get("q"), "221B Baker St");
});

test("GE03 geocoder: parsePlaces rejects invalid payloads and non-finite/out-of-bounds coords", () => {
  for (const bad of [null, undefined, 42, "geojson", [], {}, { features: "nope" }, { features: null }]) {
    assert.throws(() => parsePlaces(bad), /GeoJSON/);
  }

  const point = (lon: unknown, lat: unknown, properties: object) => ({
    geometry: { type: "Point", coordinates: [lon, lat] },
    properties,
  });

  const got = parsePlaces({
    features: [
      point(0, 0, { display_name: "Null Island" }),
      point(-180, -90, { label: "SW Corner" }),
      point(180, 90, { name: "NE Corner" }),
      point(0, 90.0001, { name: "lat too high" }),
      point(0, -90.0001, { name: "lat too low" }),
      point(180.0001, 0, { name: "lon too high" }),
      point(-180.0001, 0, { name: "lon too low" }),
      point(Number.NaN, 10, { name: "NaN lon" }),
      point(10, Number.POSITIVE_INFINITY, { name: "Inf lat" }),
      point(10, 10, { display_name: "   ", label: "", name: "\t" }),
      point(10, 10, { display_name: "   ", label: "Fallback Label", name: "Ignored Name" }),
    ],
  });

  assert.deepEqual(got, [
    { label: "Null Island", lat: 0, lon: 0 },
    { label: "SW Corner", lat: -90, lon: -180 },
    { label: "NE Corner", lat: 90, lon: 180 },
    { label: "Fallback Label", lat: 10, lon: 10 },
  ]);

  // Never invent an accuracy field or extra metadata.
  for (const place of got) {
    assert.deepEqual(Object.keys(place).sort(), ["label", "lat", "lon"]);
  }
});

test("GE03 AddressSearch: hidden when NEXT_PUBLIC_GEOCODER_URL is unset", () => {
  assert.match(componentSource, /process\.env\.NEXT_PUBLIC_GEOCODER_URL/);
  assert.match(componentSource, /const service = address\(\);/);
  assert.match(componentSource, /if \(!service\) return null;/);
});

test("GE03 AddressSearch: sends query only on submit, never on keystroke", () => {
  assert.match(componentSource, /<form[^>]*role="search"[^>]*onSubmit=\{search\}/);
  assert.match(componentSource, /onChange=\{\(e\) => setText\(e\.target\.value\)\}/);
  const fetchCalls = componentSource.match(/\bfetch\(/g) ?? [];
  assert.equal(fetchCalls.length, 1, "fetch should only be called once, inside the submit handler");
  // Guard against empty query or double submit.
  assert.match(componentSource, /if \(!text\.trim\(\) \|\| busy\) return;/);
  assert.match(componentSource, /disabled=\{busy \|\| !text\.trim\(\)\}/);
});

test("GE03 AddressSearch: discloses geocoder host to the user", () => {
  assert.match(componentSource, /Search sends the typed text to \{new URL\(service\)\.host\}\./);
});

test("GE03 AddressSearch: uses no-referrer policy and timeout with clean error/busy handling", () => {
  assert.match(componentSource, /referrerPolicy:\s*"no-referrer"/);
  assert.match(componentSource, /signal:\s*AbortSignal\.timeout\(\d[\d_]*\)/);
  assert.match(componentSource, /catch\s*\(err\)\s*\{[\s\S]*?setError\(/);
  assert.match(componentSource, /finally\s*\{[\s\S]*?setBusy\(false\)/);
  assert.match(componentSource, /role="alert"/);
});

test("GE03 AddressSearch: marks result unsaved with source geocoder and accuracy unknown", () => {
  assert.match(componentSource, /Suggestion, not saved:/);
  assert.match(componentSource, /Source:\s*geocoder,\s*accuracy not known\./);
  assert.doesNotMatch(componentSource, /accuracy\s*:\s*\d/);
  // Multiple results are presented for user selection.
  assert.match(componentSource, /aria-label="Addresses found"/);
});
