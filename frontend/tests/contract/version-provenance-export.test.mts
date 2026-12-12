import { test } from "node:test";
import assert from "node:assert/strict";
import { registerHooks } from "node:module";
import path from "node:path";
import { pathToFileURL } from "node:url";

const API_ROOT = path.resolve(import.meta.dirname, "..", "..", "src", "lib", "api");

registerHooks({
  resolve(specifier, context, nextResolve) {
    if (specifier === "./client" || specifier === "./types" || specifier === "@/lib/export/evidence-model") {
      const target =
        specifier === "@/lib/export/evidence-model"
          ? path.resolve(API_ROOT, "..", "export", "evidence-model.ts")
          : path.resolve(API_ROOT, `${specifier.slice(2)}.ts`);
      return { url: pathToFileURL(target).href, shortCircuit: true };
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

test("fetchEntityProvenance forwards ?version= when inspecting a specific version", async () => {
  const { fetchEntityProvenance } = await import("../../src/lib/api/provenance.ts");
  const originalFetch = globalThis.fetch;
  const seenUrls: string[] = [];
  globalThis.fetch = (async (input: RequestInfo | URL) => {
    seenUrls.push(String(input));
    return jsonResponse({
      entity_id: "wall-1",
      version_id: "v-1",
      provenance: "RECONSTRUCTED",
      trace_level: "session",
      evidence: [],
    });
  }) as typeof fetch;

  try {
    const res = await fetchEntityProvenance("w-1", "wall-1", "v-1");
    assert.equal(res?.version_id, "v-1");
    assert.match(seenUrls[0], /\/api\/worlds\/w-1\/entities\/wall-1\/provenance\?version=v-1$/);

    await fetchEntityProvenance("w-1", "wall-1", null);
    assert.match(seenUrls[1], /\/api\/worlds\/w-1\/entities\/wall-1\/provenance$/);
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test("fetchEntityProvenance returns null only on 404 and rethrows 500", async () => {
  const { fetchEntityProvenance } = await import("../../src/lib/api/provenance.ts");
  const originalFetch = globalThis.fetch;
  globalThis.fetch = (async () => jsonResponse({ detail: "Not found" }, 404)) as typeof fetch;
  try {
    const missing = await fetchEntityProvenance("w-1", "wall-1", "v-1");
    assert.equal(missing, null);

    globalThis.fetch = (async () => jsonResponse({ detail: "Store corrupt" }, 500)) as typeof fetch;
    await assert.rejects(() => fetchEntityProvenance("w-1", "wall-1", "v-1"), /Store corrupt/);
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test("exportWorld passes explicit version and listDerivedArtifacts reads stale_count", async () => {
  const { exportWorld, listDerivedArtifacts } = await import("../../src/lib/api/export.ts");
  const originalFetch = globalThis.fetch;
  const calls: { url: string; method: string; body?: string }[] = [];
  globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    const method = init?.method ?? "GET";
    const body = typeof init?.body === "string" ? init.body : undefined;
    calls.push({ url, method, body });
    if (url.endsWith("/derived-artifacts")) {
      return jsonResponse({
        world_id: "w-1",
        current_version_id: "v-2",
        artifacts: [{ artifact_id: "exp-1", kind: "export:glb", built_from_version_id: "v-1", stale: true }],
        stale_count: 1,
      });
    }
    return jsonResponse({
      version_id: "v-1",
      format: "glb",
      artifact_uri: "file://exp.glb",
      download_url: "/api/worlds/w-1/export/abc/download",
      content_hash: "abc",
      entities_exported: ["wall-1"],
      entities_skipped: [],
      skip_reasons: [],
      elements: [],
      evidence_summary: { total: 1, by_state: { measured: 1 } },
    });
  }) as typeof fetch;

  try {
    const exp = await exportWorld("w-1", "glb", "v-1");
    assert.equal(exp.version_id, "v-1");
    assert.equal(calls[0].method, "POST");
    assert.deepEqual(JSON.parse(calls[0].body ?? "{}"), { format: "glb", version: "v-1" });

    const derived = await listDerivedArtifacts("w-1");
    assert.equal(derived.stale_count, 1);
    assert.equal(derived.artifacts[0].stale, true);
    assert.match(calls[1].url, /\/api\/worlds\/w-1\/derived-artifacts$/);
  } finally {
    globalThis.fetch = originalFetch;
  }
});
