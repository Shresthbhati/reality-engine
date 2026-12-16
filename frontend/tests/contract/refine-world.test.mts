import assert from "node:assert/strict";
import { registerHooks } from "node:module";
import test from "node:test";

registerHooks({
  resolve(specifier, context, nextResolve) {
    if (specifier === "./client") {
      return { url: new URL("../../src/lib/api/client.ts", import.meta.url).href, shortCircuit: true };
    }
    return nextResolve(specifier, context);
  },
});

const { ApiError } = await import("../../src/lib/api/client.ts");
const { refineWorld } = await import("../../src/lib/api/refine.ts");

async function withStubbedFetch(
  handler: (url: string, init?: RequestInit) => Promise<Response> | Response,
  fn: (calls: Array<{ url: string; init?: RequestInit }>) => Promise<void>,
) {
  const realFetch = globalThis.fetch;
  const calls: Array<{ url: string; init?: RequestInit }> = [];
  globalThis.fetch = (async (url: string | URL, init?: RequestInit) => {
    calls.push({ url: String(url), init });
    return handler(String(url), init);
  }) as typeof fetch;
  try {
    await fn(calls);
  } finally {
    globalThis.fetch = realFetch;
  }
}

test("refineWorld posts bounded budget and returns committed refinement version", async () => {
  await withStubbedFetch(
    async () =>
      new Response(
        JSON.stringify({
          committed: true,
          version_id: "ver_refined_2",
          parent_version_id: "ver_1",
          report: {
            tasks_evaluated: 2,
            tasks_succeeded: 1,
            tasks_unavailable: 1,
            stop_reason: "budget_exhausted",
            iterations: 2,
            history: [{ task: "more_views", status: "succeeded" }],
            engines_registered: [],
          },
        }),
        { status: 200, headers: { "content-type": "application/json" } },
      ),
    async (calls) => {
      const res = await refineWorld("wld/1", { max_iterations: 4, time_budget_s: 15 });
      assert.equal(calls.length, 1);
      assert.ok(calls[0].url.endsWith("/api/worlds/wld%2F1/refine"));
      assert.equal(calls[0].init?.method, "POST");
      assert.deepEqual(JSON.parse(String(calls[0].init?.body)), { max_iterations: 4, time_budget_s: 15 });
      assert.equal(res.committed, true);
      assert.equal(res.version_id, "ver_refined_2");
      assert.equal(res.report.tasks_unavailable, 1);
    },
  );
});

test("refineWorld preserves committed: false and unavailable-engine reason without masking", async () => {
  await withStubbedFetch(
    async () =>
      new Response(
        JSON.stringify({
          committed: false,
          version_id: "ver_1",
          report: {
            tasks_evaluated: 1,
            tasks_succeeded: 0,
            tasks_unavailable: 1,
            stop_reason: "no_progress",
            iterations: 1,
            history: [{ task: "segment", status: "unavailable" }],
            engines_registered: [],
          },
          reason: "no net change to the world",
        }),
        { status: 200, headers: { "content-type": "application/json" } },
      ),
    async () => {
      const res = await refineWorld("wld_abc");
      assert.equal(res.committed, false);
      assert.equal(res.version_id, "ver_1");
      assert.equal(res.reason, "no net change to the world");
      assert.equal(res.report.tasks_unavailable, 1);
    },
  );
});

test("refineWorld rejects invalid inputs before making a network call", async () => {
  await withStubbedFetch(
    async () => {
      throw new Error("network must not be called for invalid inputs");
    },
    async (calls) => {
      await assert.rejects(() => refineWorld("  "), (e: unknown) => e instanceof ApiError && e.status === 400);
      await assert.rejects(() => refineWorld("w1", { max_iterations: 0 }), (e: unknown) => e instanceof ApiError && e.status === 422);
      await assert.rejects(() => refineWorld("w1", { max_iterations: 11 }), (e: unknown) => e instanceof ApiError && e.status === 422);
      await assert.rejects(() => refineWorld("w1", { time_budget_s: 0 }), (e: unknown) => e instanceof ApiError && e.status === 422);
      await assert.rejects(() => refineWorld("w1", { time_budget_s: 121 }), (e: unknown) => e instanceof ApiError && e.status === 422);
      assert.equal(calls.length, 0);
    },
  );
});

test("refineWorld surfaces ApiError on HTTP errors and malformed responses", async () => {
  await withStubbedFetch(
    async () => new Response(JSON.stringify({ detail: "World not found" }), { status: 404, headers: { "content-type": "application/json" } }),
    async () => {
      await assert.rejects(
        () => refineWorld("w_missing"),
        (e: unknown) => e instanceof ApiError && e.status === 404 && e.message.includes("World not found"),
      );
    },
  );

  await withStubbedFetch(
    async () => new Response(JSON.stringify({ ok: true }), { status: 200, headers: { "content-type": "application/json" } }),
    async () => {
      await assert.rejects(
        () => refineWorld("w_bad"),
        (e: unknown) => e instanceof ApiError && e.status === 502,
      );
    },
  );
});
