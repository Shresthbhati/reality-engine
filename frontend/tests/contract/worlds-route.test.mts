/**
 * Contract tests for the Next.js worlds proxy (`src/app/api/worlds/route.ts`).
 *
 * Verifies the Next.js route-handler signature, query parameter forwarding
 * (including `status=trash` -> `status=trashed`), and error/502/503 handling.
 *
 * Run with: npm run test:contract
 */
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

type Handler = typeof import("../../src/app/api/worlds/route.ts").GET;

async function loadHandler(): Promise<Handler> {
  const mod = await import("../../src/app/api/worlds/route.ts");
  return mod.GET;
}

function makeRequest(url: string) {
  return { url } as unknown as import("next/server").NextRequest;
}

async function withFetchStub(
  impl: (input: string | URL | Request, init?: RequestInit) => Promise<Response>,
  fn: () => Promise<void>,
): Promise<void> {
  const original = globalThis.fetch;
  globalThis.fetch = impl as unknown as typeof globalThis.fetch;
  try {
    await fn();
  } finally {
    globalThis.fetch = original;
  }
}

test("worlds GET forwards { items } on 200", async () => {
  const GET = await loadHandler();
  let seenUrl = "";
  await withFetchStub(
    async (input) => {
      seenUrl = String(input);
      return new Response(JSON.stringify({ items: [{ id: "w-1", name: "Room" }] }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    },
    async () => {
      const res = await GET(makeRequest("http://localhost:3000/api/worlds"));
      assert.equal(res.status, 200);
      assert.equal(seenUrl, "http://localhost:8100/api/worlds");
      assert.deepEqual(await res.json(), { items: [{ id: "w-1", name: "Room" }] });
    },
  );
});

test("worlds GET maps status=trash to status=trashed", async () => {
  const GET = await loadHandler();
  let seenUrl = "";
  await withFetchStub(
    async (input) => {
      seenUrl = String(input);
      return new Response(JSON.stringify({ items: [] }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    },
    async () => {
      const res = await GET(makeRequest("http://localhost:3000/api/worlds?status=trash"));
      assert.equal(res.status, 200);
      assert.equal(seenUrl, "http://localhost:8100/api/worlds?status=trashed");
    },
  );
});

test("worlds GET returns 502 on empty or non-JSON 200 response", async () => {
  const GET = await loadHandler();
  await withFetchStub(
    async () => new Response("", { status: 200 }),
    async () => {
      const res = await GET(makeRequest("http://localhost:3000/api/worlds"));
      assert.equal(res.status, 502);
    },
  );
});

test("worlds GET returns 503 when backend is unreachable", async () => {
  const GET = await loadHandler();
  await withFetchStub(
    async () => {
      throw new TypeError("fetch failed");
    },
    async () => {
      const res = await GET(makeRequest("http://localhost:3000/api/worlds"));
      assert.equal(res.status, 503);
      const body = (await res.json()) as { available?: boolean };
      assert.equal(body.available, false);
    },
  );
});
