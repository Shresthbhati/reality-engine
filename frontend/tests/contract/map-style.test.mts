/**
 * Map style configuration (PL06): default OpenFreeMap liberty, overridable via
 * NEXT_PUBLIC_MAP_STYLE_URL; satellite off by default and requires both
 * satellite env vars; http:// addresses are refused.
 */
import { test } from "node:test";
import assert from "node:assert/strict";
import { mapStyleConfig } from "../../src/lib/map/map-style.ts";

const ENV = ["NEXT_PUBLIC_MAP_STYLE_URL", "NEXT_PUBLIC_SATELLITE_TILES_URL", "NEXT_PUBLIC_SATELLITE_ATTRIBUTION"];

function setEnv(values: Partial<Record<string, string>>) {
  for (const [k, v] of Object.entries(values)) {
    if (v === undefined) delete process.env[k];
    else process.env[k] = v;
  }
}

test.afterEach(() => {
  for (const k of ENV) delete process.env[k];
});

test("default style is OpenFreeMap liberty; satellite off", () => {
  setEnv({});
  const c = mapStyleConfig();
  assert.strictEqual(c.styleUrl, "https://tiles.openfreemap.org/styles/liberty");
  assert.strictEqual(c.satellite, false);
  assert.strictEqual(c.satelliteUrl, null);
  assert.strictEqual(c.satelliteAttribution, null);
});

test("NEXT_PUBLIC_MAP_STYLE_URL overrides the default", () => {
  setEnv({ NEXT_PUBLIC_MAP_STYLE_URL: "https://example.com/style.json" });
  const c = mapStyleConfig();
  assert.strictEqual(c.styleUrl, "https://example.com/style.json");
  assert.strictEqual(c.satellite, false);
});

test("satellite on only when both satellite env vars are set", () => {
  setEnv({
    NEXT_PUBLIC_SATELLITE_TILES_URL: "https://tiles.example.com/sat/{z}/{x}/{y}",
    NEXT_PUBLIC_SATELLITE_ATTRIBUTION: "© Example",
  });
  const c = mapStyleConfig();
  assert.strictEqual(c.satellite, true);
  assert.strictEqual(c.satelliteUrl, "https://tiles.example.com/sat/{z}/{x}/{y}");
  assert.strictEqual(c.satelliteAttribution, "© Example");
});

test("only one satellite var set → satellite off and one console warning", () => {
  const warns: string[] = [];
  const origWarn = console.warn;
  console.warn = (m: unknown) => warns.push(String(m));
  try {
    setEnv({ NEXT_PUBLIC_SATELLITE_TILES_URL: "https://tiles.example.com/sat/{z}/{x}/{y}" });
    const c = mapStyleConfig();
    assert.strictEqual(c.satellite, false);
    assert.strictEqual(warns.length, 1);
  } finally {
    console.warn = origWarn;
    setEnv({});
  }
});

test("http:// style URL is refused", () => {
  setEnv({ NEXT_PUBLIC_MAP_STYLE_URL: "http://example.com/style.json" });
  assert.throws(() => mapStyleConfig(), /must use https/);
});

test("http:// satellite URL is refused", () => {
  setEnv({
    NEXT_PUBLIC_SATELLITE_TILES_URL: "http://tiles.example.com/sat/{z}/{x}/{y}",
    NEXT_PUBLIC_SATELLITE_ATTRIBUTION: "© Example",
  });
  assert.throws(() => mapStyleConfig(), /must use https/);
});
