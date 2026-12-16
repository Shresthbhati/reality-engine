import test from "node:test";
import assert from "node:assert/strict";
import {
  assertLocalBackend,
  percentile,
  validateStressPlan,
} from "../../e2e/upload-stress-helpers.ts";

test("assertLocalBackend allows loopback hosts and rejects remote hosts", () => {
  assert.doesNotThrow(() => assertLocalBackend("http://localhost:8210"));
  assert.doesNotThrow(() => assertLocalBackend("http://127.0.0.1:8210"));
  assert.throws(() => assertLocalBackend("https://staging.example.com"), /non-local backend/);
});

test("validateStressPlan rejects unsafe counts, unsupported types, empty files, and total byte caps", () => {
  assert.throws(
    () => validateStressPlan([{ name: "a.jpg", size: 100 }], { count: 0 }),
    /Unsafe upload count/,
  );
  assert.throws(
    () => validateStressPlan([{ name: "a.jpg", size: 100 }], { count: 2001 }),
    /Unsafe upload count/,
  );
  assert.throws(
    () => validateStressPlan([{ name: "bad.txt", size: 100 }], { count: 1 }),
    /unsupported file/,
  );
  assert.throws(
    () => validateStressPlan([{ name: "empty.jpg", size: 0 }], { count: 1 }),
    /empty \(0-byte\)/,
  );
  assert.throws(
    () => validateStressPlan([{ name: "big.jpg", size: 500 }], { count: 1, maxFileBytes: 400 }),
    /oversized file/,
  );
  assert.throws(
    () =>
      validateStressPlan(
        [
          { name: "a.jpg", size: 600 },
          { name: "b.jpg", size: 600 },
        ],
        { count: 2, maxTotalBytes: 1000 },
      ),
    /unsafe total batch size/i,
  );

  const ok = validateStressPlan(
    [
      { name: "a.jpg", size: 100_000 },
      { name: "b.webp", size: 200_000 },
    ],
    { count: 2, maxTotalBytes: 1_000_000 },
  );
  assert.equal(ok.totalBytes, 300_000);
  assert.equal(ok.minBytes, 100_000);
  assert.equal(ok.maxBytes, 200_000);
  assert.equal(ok.avgBytes, 150_000);
});

test("percentile computes p50 and p95 accurately", () => {
  const samples = Array.from({ length: 100 }, (_, i) => i + 1);
  assert.equal(percentile(samples, 50), 50);
  assert.equal(percentile(samples, 95), 95);
  assert.equal(percentile([], 95), 0);
});
