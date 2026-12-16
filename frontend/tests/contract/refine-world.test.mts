import assert from "node:assert/strict";
import http from "node:http";
import { registerHooks } from "node:module";
import test from "node:test";

registerHooks({
  resolve(specifier, context, nextResolve) {
    if (specifier === "./client") {
      return { url: new URL("../../src/lib/api/client.ts", import.meta.url).href, shortCircuit: true };
    }
    if (specifier === "next/server") {
      return { url: new URL("./next-server-stub.mjs", import.meta.url).href, shortCircuit: true };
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

  // Incomplete report object (missing engines_registered / iterations) must fail closed with 502, not crash UI.
  await withStubbedFetch(
    async () =>
      new Response(JSON.stringify({ committed: true, version_id: "v2", report: {} }), {
        status: 200,
        headers: { "content-type": "application/json" },
      }),
    async () => {
      await assert.rejects(
        () => refineWorld("w_partial_report"),
        (e: unknown) => e instanceof ApiError && e.status === 502,
      );
    },
  );
});

test("refineWorld exercises real Next.js catch-all proxy POST route against HTTP backend contract", async () => {
  const server = http.createServer(async (req, res) => {
    const chunks: Buffer[] = [];
    for await (const chunk of req) chunks.push(Buffer.from(chunk));
    const rawBody = Buffer.concat(chunks).toString("utf8");
    const parsed = rawBody ? (JSON.parse(rawBody) as { max_iterations?: number; time_budget_s?: number }) : {};

    if (req.url === "/api/worlds/wld_commit/refine" && req.method === "POST") {
      assert.equal(parsed.max_iterations, 5);
      assert.equal(parsed.time_budget_s, 30);
      res.writeHead(200, { "content-type": "application/json" });
      res.end(
        JSON.stringify({
          committed: true,
          version_id: "ver_2",
          parent_version_id: "ver_1",
          report: {
            tasks_evaluated: 1,
            tasks_succeeded: 1,
            tasks_unavailable: 0,
            stop_reason: "empty_heap",
            iterations: 1,
            history: [{ task: "more_views", status: "succeeded" }],
            engines_registered: [],
          },
        }),
      );
      return;
    }

    if (req.url === "/api/worlds/wld_noop/refine" && req.method === "POST") {
      res.writeHead(200, { "content-type": "application/json" });
      res.end(
        JSON.stringify({
          committed: false,
          version_id: "ver_1",
          report: {
            tasks_evaluated: 1,
            tasks_succeeded: 0,
            tasks_unavailable: 1,
            stop_reason: "no_executor_available",
            iterations: 1,
            history: [{ task: "redetect_crop", status: "unavailable" }],
            engines_registered: [],
          },
          reason: "no net change to the world",
        }),
      );
      return;
    }

    res.writeHead(404, { "content-type": "application/json" });
    res.end(JSON.stringify({ detail: "World not found" }));
  });

  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", () => resolve()));
  const addr = server.address();
  assert.ok(addr && typeof addr === "object");

  const prevBackendUrl = process.env.REALITY_BACKEND_URL;
  process.env.REALITY_BACKEND_URL = `http://127.0.0.1:${addr.port}`;
  const { POST } = await import(`../../src/app/api/[...path]/route.ts?t=${Date.now()}`);

  const realFetch = globalThis.fetch;
  globalThis.fetch = (async (input: string | URL, init?: RequestInit) => {
    const urlStr = String(input);
    if (urlStr.startsWith("/api/")) {
      const fullUrl = new URL(`http://localhost:3210${urlStr}`);
      const segs = fullUrl.pathname.replace(/^\/api\//, "").split("/");
      const reqObj = {
        method: init?.method ?? "POST",
        url: fullUrl.toString(),
        nextUrl: fullUrl,
        headers: new Headers(init?.headers),
        body: init?.body ?? undefined,
        signal: init?.signal ?? new AbortController().signal,
      };
      return POST(reqObj as never, { params: Promise.resolve({ path: segs }) });
    }
    return realFetch(input, init);
  }) as typeof fetch;

  try {
    const committed = await refineWorld("wld_commit");
    assert.equal(committed.committed, true);
    assert.equal(committed.version_id, "ver_2");
    assert.equal(committed.parent_version_id, "ver_1");

    const noop = await refineWorld("wld_noop");
    assert.equal(noop.committed, false);
    assert.equal(noop.reason, "no net change to the world");
    assert.equal(noop.report.tasks_unavailable, 1);

    await assert.rejects(
      () => refineWorld("wld_missing"),
      (e: unknown) => e instanceof ApiError && e.status === 404 && e.message.includes("World not found"),
    );
  } finally {
    globalThis.fetch = realFetch;
    if (prevBackendUrl === undefined) delete process.env.REALITY_BACKEND_URL;
    else process.env.REALITY_BACKEND_URL = prevBackendUrl;
    await new Promise<void>((resolve, reject) => server.close((err) => (err ? reject(err) : resolve())));
  }
});
