import { test } from "node:test";
import assert from "node:assert/strict";
import { registerHooks } from "node:module";
import path from "node:path";
import { pathToFileURL } from "node:url";

const API_ROOT = path.resolve(import.meta.dirname, "..", "..", "src", "lib", "api");

registerHooks({
  resolve(specifier, context, nextResolve) {
    if (specifier === "./client" || specifier === "./reconstruction-decision") {
      return {
        url: pathToFileURL(path.resolve(API_ROOT, `${specifier.slice(2)}.ts`)).href,
        shortCircuit: true,
      };
    }
    return nextResolve(specifier, context);
  },
});

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "content-type": "application/json" },
  });
}

test("createReconstructionFromPath posts to /api/reconstructions/from-path and surfaces 404 reason", async () => {
  const { createReconstructionFromPath } = await import("../../src/lib/api/reconstructions.ts");
  const originalFetch = globalThis.fetch;
  const seen: { url: string; method: string; body?: string }[] = [];

  globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
    seen.push({ url: String(input), method: init?.method ?? "GET", body: typeof init?.body === "string" ? init.body : undefined });
    if (seen.length === 1) {
      return jsonResponse({ detail: "path not found: C:\\missing" }, 404);
    }
    return jsonResponse({ world_id: "wld_1", session_id: "sess_1", job_id: "job_1", evidence: [], rejected: [], coalesced: false, created_world: true }, 202);
  }) as typeof fetch;

  try {
    await assert.rejects(() => createReconstructionFromPath("C:\\missing"), /path not found: C:\\missing/);
    assert.equal(seen[0].method, "POST");
    assert.match(seen[0].url, /\/api\/reconstructions\/from-path$/);

    const ok = await createReconstructionFromPath("C:\\room", { worldId: "wld_1" });
    assert.equal(ok.world_id, "wld_1");
    assert.deepEqual(JSON.parse(seen[1].body ?? "{}"), { path: "C:\\room", world_id: "wld_1", name: null });
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test("getSystemTools and setColmapPath hit /api/system/tools endpoints", async () => {
  const { getSystemTools, setColmapPath } = await import("../../src/lib/api/system-tools.ts");
  const originalFetch = globalThis.fetch;
  const calls: { url: string; method: string; body?: string }[] = [];

  globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
    calls.push({ url: String(input), method: init?.method ?? "GET", body: typeof init?.body === "string" ? init.body : undefined });
    return jsonResponse({
      colmap: { found: true, path: "C:\\colmap\\colmap.exe", source: "explicit", tried: [], warnings: [], saved_path: "C:\\colmap\\colmap.exe", env_vars: [], settings_file: "tools.json", message: "ok" },
      video: { available: true, backend: "opencv", detail: "ready" },
    });
  }) as typeof fetch;

  try {
    const tools = await getSystemTools();
    assert.equal(tools.colmap.found, true);
    assert.match(calls[0].url, /\/api\/system\/tools$/);

    await setColmapPath("C:\\colmap\\colmap.exe");
    assert.equal(calls[1].method, "PUT");
    assert.match(calls[1].url, /\/api\/system\/tools\/colmap$/);
    assert.deepEqual(JSON.parse(calls[1].body ?? "{}"), { path: "C:\\colmap\\colmap.exe" });
  } finally {
    globalThis.fetch = originalFetch;
  }
});
