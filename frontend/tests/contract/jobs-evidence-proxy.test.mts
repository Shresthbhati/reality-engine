import { test } from "node:test";
import assert from "node:assert/strict";
import { registerHooks } from "node:module";

registerHooks({
  resolve(specifier, context, nextResolve) {
    if (specifier === "next/server") {
      return { url: new URL("./next-server-stub.mjs", import.meta.url).href, shortCircuit: true };
    }
    return nextResolve(specifier, context);
  },
});

function makeJsonRequest(bodyText: string, url = "http://localhost:3000/api/jobs/compile") {
  return {
    url,
    nextUrl: new URL(url),
    signal: new AbortController().signal,
    json: async () => JSON.parse(bodyText),
  } as unknown as import("next/server").NextRequest;
}

async function withEnvAndFetch(
  token: string | undefined,
  impl: (input: string | URL | Request, init?: RequestInit) => Promise<Response>,
  fn: () => Promise<void>,
) {
  const prevToken = process.env.REALITY_API_TOKEN;
  const prevFetch = globalThis.fetch;
  if (token === undefined) delete process.env.REALITY_API_TOKEN;
  else process.env.REALITY_API_TOKEN = token;
  globalThis.fetch = impl as typeof fetch;
  try {
    await fn();
  } finally {
    globalThis.fetch = prevFetch;
    if (prevToken === undefined) delete process.env.REALITY_API_TOKEN;
    else process.env.REALITY_API_TOKEN = prevToken;
  }
}

test("jobs/compile proxy validates input, forwards bearer token, and preserves non-JSON error status", async () => {
  const { POST } = await import("../../src/app/api/jobs/compile/route.ts");

  const badJson = await POST(makeJsonRequest("{not-json"));
  assert.equal(badJson.status, 400);

  const missingField = await POST(makeJsonRequest(JSON.stringify({})));
  assert.equal(missingField.status, 400);

  const seenHeaders: Record<string, string>[] = [];
  await withEnvAndFetch(
    "secret-tok",
    async (_input, init) => {
      seenHeaders.push(Object.fromEntries(new Headers(init?.headers).entries()));
      return new Response("<html>Bad Gateway</html>", { status: 502 });
    },
    async () => {
      const res = await POST(makeJsonRequest(JSON.stringify({ dataset_path: "/tmp/room" })));
      assert.equal(res.status, 502);
      assert.equal(seenHeaders[0].authorization, "Bearer secret-tok");
      const body = (await res.json()) as { error: string };
      assert.match(body.error, /HTTP 502/);
    },
  );

  await withEnvAndFetch(
    undefined,
    async () => new Response("", { status: 200 }),
    async () => {
      const res = await POST(makeJsonRequest(JSON.stringify({ dataset_path: "/tmp/room" })));
      assert.equal(res.status, 502);
    },
  );
});

test("jobs/ingest proxy forwards bearer token and handles non-JSON 500", async () => {
  const { POST } = await import("../../src/app/api/jobs/ingest/route.ts");

  const missing = await POST(makeJsonRequest(JSON.stringify({ folder: "/tmp/a" }), "http://localhost:3000/api/jobs/ingest"));
  assert.equal(missing.status, 400);

  const seenHeaders: Record<string, string>[] = [];
  await withEnvAndFetch(
    "ingest-tok",
    async (_input, init) => {
      seenHeaders.push(Object.fromEntries(new Headers(init?.headers).entries()));
      return new Response("Internal error", { status: 500 });
    },
    async () => {
      const res = await POST(
        makeJsonRequest(JSON.stringify({ folder: "/tmp/a", output: "/tmp/out" }), "http://localhost:3000/api/jobs/ingest"),
      );
      assert.equal(res.status, 500);
      assert.equal(seenHeaders[0].authorization, "Bearer ingest-tok");
    },
  );
});

test("evidence/[evidenceId] GET and DELETE forward bearer token and preserve status", async () => {
  const { GET, DELETE } = await import("../../src/app/api/evidence/[evidenceId]/route.ts");
  const seen: { method: string; url: string; auth: string | null }[] = [];

  await withEnvAndFetch(
    "ev-tok",
    async (input, init) => {
      const h = new Headers(init?.headers);
      seen.push({ method: init?.method ?? "GET", url: String(input), auth: h.get("authorization") });
      if (init?.method === "DELETE") return new Response(null, { status: 204 });
      return new Response(JSON.stringify({ items: [] }), { status: 200 });
    },
    async () => {
      const getRes = await GET(makeJsonRequest("{}", "http://localhost:3000/api/evidence/quality?foo=bar"), {
        params: Promise.resolve({ evidenceId: "quality" }),
      });
      assert.equal(getRes.status, 200);
      assert.match(seen[0].url, /\/api\/evidence\/quality\?foo=bar$/);
      assert.equal(seen[0].auth, "Bearer ev-tok");

      const delRes = await DELETE(makeJsonRequest("{}", "http://localhost:3000/api/evidence/ev_1"), {
        params: Promise.resolve({ evidenceId: "ev_1" }),
      });
      assert.equal(delRes.status, 204);
      assert.equal(seen[1].auth, "Bearer ev-tok");
    },
  );
});
