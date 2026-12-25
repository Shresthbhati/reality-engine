import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { crc32 } from "node:zlib";
import { expect, test } from "@playwright/test";
import { API_URL } from "./support";
import {
  DEFAULT_UPLOAD_CONCURRENCY,
  MAX_FILES_PER_SESSION,
  MAX_UPLOAD_BYTES,
} from "../src/lib/capture/upload-queue-model";
import { isSupportedMediaFile } from "../src/lib/reconstruct/upload-files";
import {
  DEFAULT_MAX_TOTAL_STRESS_BYTES,
  assertLocalBackend,
  generateRealisticImageBatch,
  inspectFiles,
  percentile,
  validateStressPlan,
} from "./upload-stress-helpers";

const ENABLED = process.env.REAL_UPLOAD_STRESS === "1";

const TINY_PNG = Buffer.from(
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8/5+hHgAHggJ/PchI7wAAAABJRU5ErkJggg==",
  "base64",
);

function makeDistinctPng(label: string): Buffer {
  const textData = Buffer.concat([Buffer.from("Comment\0"), Buffer.from(label)]);
  const len = Buffer.alloc(4);
  len.writeUInt32BE(textData.length, 0);
  const type = Buffer.from("tEXt");
  const crcBuf = Buffer.alloc(4);
  crcBuf.writeUInt32BE(crc32(Buffer.concat([type, textData])) >>> 0, 0);
  const chunk = Buffer.concat([len, type, textData, crcBuf]);
  return Buffer.concat([TINY_PNG.subarray(0, TINY_PNG.length - 12), chunk, TINY_PNG.subarray(TINY_PNG.length - 12)]);
}

function assertLocalBackendEnv() {
  assertLocalBackend(API_URL);
  if (process.env.NEXT_PUBLIC_API_BASE_URL) assertLocalBackend(process.env.NEXT_PUBLIC_API_BASE_URL);
  if (process.env.REALITY_BACKEND_URL) assertLocalBackend(process.env.REALITY_BACKEND_URL);
}

test.describe("opt-in real-backend upload stress", () => {
  test.skip(!ENABLED, "Opt-in only: run via `npm run test:e2e:upload-stress` (REAL_UPLOAD_STRESS=1).");

  test("uploads a configurable large photo set through real UI, Next proxy, and FastAPI without launching COLMAP", async ({
    page,
    request,
  }, testInfo) => {
    test.setTimeout(10 * 60_000);
    assertLocalBackendEnv();

    const requestedCount = Number(process.env.UPLOAD_STRESS_COUNT ?? "100");
    if (!Number.isInteger(requestedCount) || requestedCount < 1 || requestedCount > MAX_FILES_PER_SESSION) {
      throw new Error(
        `UPLOAD_STRESS_COUNT must be an integer between 1 and ${MAX_FILES_PER_SESSION}, got ${process.env.UPLOAD_STRESS_COUNT}`,
      );
    }

    const customDir = process.env.UPLOAD_STRESS_DIR?.trim() || "";
    const tempDir = fs.mkdtempSync(path.join(os.tmpdir(), "re-upload-stress-"));
    const filePaths: string[] = [];
    let totalBytes = 0;

    try {
      if (customDir) {
        if (!fs.existsSync(customDir)) {
          throw new Error(`UPLOAD_STRESS_DIR does not exist: ${customDir}`);
        }
        const entries = fs
          .readdirSync(customDir, { withFileTypes: true })
          .filter((e) => e.isFile())
          .map((e) => path.join(customDir, e.name))
          .filter((p) => {
            const st = fs.statSync(p);
            return st.size > 0 && st.size <= MAX_UPLOAD_BYTES && isSupportedMediaFile({ name: path.basename(p), type: "" });
          })
          .sort();
        if (entries.length === 0) {
          throw new Error(`UPLOAD_STRESS_DIR contains no supported media files: ${customDir}`);
        }
        for (const p of entries.slice(0, requestedCount)) {
          filePaths.push(p);
          totalBytes += fs.statSync(p).size;
        }
      } else {
        for (let i = 0; i < requestedCount; i += 1) {
          const name = `stress_${String(i).padStart(4, "0")}.png`;
          const p = path.join(tempDir, name);
          const buf = makeDistinctPng(name);
          fs.writeFileSync(p, buf);
          filePaths.push(p);
          totalBytes += buf.length;
        }
      }

      let inFlight = 0;
      let peakInFlight = 0;
      const failuresByStatus: Record<string, number> = {};

      page.on("request", (req) => {
        if (req.url().includes("/api/uploads") && req.method() === "POST") {
          inFlight += 1;
          if (inFlight > peakInFlight) peakInFlight = inFlight;
        }
      });
      page.on("requestfinished", (req) => {
        if (req.url().includes("/api/uploads") && req.method() === "POST") {
          inFlight = Math.max(0, inFlight - 1);
        }
      });
      page.on("requestfailed", (req) => {
        if (req.url().includes("/api/uploads") && req.method() === "POST") {
          inFlight = Math.max(0, inFlight - 1);
          const key = req.failure()?.errorText || "network_error";
          failuresByStatus[key] = (failuresByStatus[key] ?? 0) + 1;
        }
      });
      page.on("response", (res) => {
        if (res.url().includes("/api/uploads") && res.request().method() === "POST" && res.status() >= 400) {
          const key = `HTTP_${res.status()}`;
          failuresByStatus[key] = (failuresByStatus[key] ?? 0) + 1;
        }
      });

      await page.goto("/capture");
      await page.getByRole("button", { name: "Add Photographs" }).click();

      const sessionCreated = page.waitForResponse(
        (r) => r.url().endsWith("/api/sessions") && r.request().method() === "POST",
      );

      const t0 = Date.now();
      await page.getByTestId("capture-photo-input").setInputFiles(filePaths);

      const sesRes = await sessionCreated;
      expect(sesRes.status()).toBe(201);
      const { id: sessionId } = (await sesRes.json()) as { id: string };

      const summary = page.getByTestId("upload-queue-summary");
      await expect(summary).toContainText(`${filePaths.length} file`, { timeout: 60_000 });
      await expect(page.getByTestId("upload-queue-panel")).toContainText(`${filePaths.length} of ${filePaths.length} files uploaded`, {
        timeout: 8 * 60_000,
      });
      const elapsedMs = Date.now() - t0;

      // Verify persisted evidence count and unique IDs through real FastAPI backend
      const evRes = await request.get(`${API_URL}/api/evidence?session_id=${encodeURIComponent(sessionId)}`);
      expect(evRes.ok()).toBe(true);
      const evBody = (await evRes.json()) as { items: { id: string; name: string }[] };
      const uniqueEvidenceIds = new Set(evBody.items.map((e) => e.id));
      expect(evBody.items.length).toBe(filePaths.length);
      expect(uniqueEvidenceIds.size).toBe(filePaths.length);
      expect(evBody.items.every((e) => typeof e.id === "string" && e.id.startsWith("ev_"))).toBe(true);
      expect(peakInFlight).toBeLessThanOrEqual(DEFAULT_UPLOAD_CONCURRENCY);
      expect(Object.keys(failuresByStatus)).toEqual([]);

      // Verify NO reconstruction job was enqueued
      const jobsRes = await request.get(`${API_URL}/api/jobs`);
      expect(jobsRes.ok()).toBe(true);
      const jobsBody = (await jobsRes.json()) as { items: { id: string; type: string; entity_id: string }[] };
      const reconJobs = jobsBody.items.filter((j) => j.entity_id === sessionId && j.type.includes("reconstruct"));
      expect(reconJobs).toEqual([]);

      const memoryMb = await page.evaluate(() => {
        const mem = (performance as unknown as { memory?: { usedJSHeapSize: number } }).memory;
        return mem ? Number((mem.usedJSHeapSize / (1024 * 1024)).toFixed(2)) : null;
      });

      const report = {
        dataset: customDir || "generated-distinct-pngs",
        sessionId,
        count: filePaths.length,
        totalBytes,
        elapsedMs,
        filesPerSec: Number((filePaths.length / Math.max(0.001, elapsedMs / 1000)).toFixed(2)),
        peakInFlight,
        failuresByStatus,
        persistedCount: evBody.items.length,
        uniqueEvidenceCount: uniqueEvidenceIds.size,
        sampleEvidenceIds: evBody.items.slice(0, 5).map((e) => e.id),
        usedJSHeapSizeMB: memoryMb ?? "unavailable",
      };
      console.log("UPLOAD_STRESS_REPORT:", JSON.stringify(report, null, 2));
      await testInfo.attach("upload-stress-report", {
        body: JSON.stringify(report, null, 2),
        contentType: "application/json",
      });
    } finally {
      fs.rmSync(tempDir, { recursive: true, force: true });
    }
  });

  test("uploads a mixed queue of distinct and byte-identical files concurrently without errors or retries", async ({
    page,
    request,
  }, testInfo) => {
    test.setTimeout(5 * 60_000);
    assertLocalBackend(API_URL);

    const distinctCount = 20;
    const duplicateCount = 10; // all 10 share identical bytes -> 1 unique evidence row
    const totalCount = distinctCount + duplicateCount;
    const expectedUniqueCount = distinctCount + 1;

    const tempDir = fs.mkdtempSync(path.join(os.tmpdir(), "re-upload-stress-mixed-"));
    const filePaths: string[] = [];
    let totalBytes = 0;

    try {
      for (let i = 0; i < distinctCount; i += 1) {
        const name = `mix_distinct_${String(i).padStart(3, "0")}.png`;
        const p = path.join(tempDir, name);
        const buf = makeDistinctPng(name);
        fs.writeFileSync(p, buf);
        filePaths.push(p);
        totalBytes += buf.length;
      }
      for (let i = 0; i < duplicateCount; i += 1) {
        const name = `mix_dup_${String(i).padStart(3, "0")}.png`;
        const p = path.join(tempDir, name);
        fs.writeFileSync(p, TINY_PNG);
        filePaths.push(p);
        totalBytes += TINY_PNG.length;
      }

      let inFlight = 0;
      let peakInFlight = 0;
      const failuresByStatus: Record<string, number> = {};

      page.on("request", (req) => {
        if (req.url().includes("/api/uploads") && req.method() === "POST") {
          inFlight += 1;
          if (inFlight > peakInFlight) peakInFlight = inFlight;
        }
      });
      page.on("requestfinished", (req) => {
        if (req.url().includes("/api/uploads") && req.method() === "POST") {
          inFlight = Math.max(0, inFlight - 1);
        }
      });
      page.on("response", (res) => {
        if (res.url().includes("/api/uploads") && res.request().method() === "POST" && res.status() >= 400) {
          const key = `HTTP_${res.status()}`;
          failuresByStatus[key] = (failuresByStatus[key] ?? 0) + 1;
        }
      });

      await page.goto("/capture");
      await page.getByRole("button", { name: "Add Photographs" }).click();

      const sessionCreated = page.waitForResponse(
        (r) => r.url().endsWith("/api/sessions") && r.request().method() === "POST",
      );

      const t0 = Date.now();
      await page.getByTestId("capture-photo-input").setInputFiles(filePaths);

      const sesRes = await sessionCreated;
      expect(sesRes.status()).toBe(201);
      const { id: sessionId } = (await sesRes.json()) as { id: string };

      const summary = page.getByTestId("upload-queue-summary");
      await expect(summary).toContainText(`${totalCount} files`, { timeout: 60_000 });
      await expect(summary).toContainText(`${totalCount} accepted`, { timeout: 120_000 });
      await expect(summary).toContainText(`${expectedUniqueCount} unique evidence`);
      await expect(summary).toContainText(`${duplicateCount - 1} deduplicated`);
      await expect(page.getByTestId("retry-failed-btn")).toBeHidden();
      const elapsedMs = Date.now() - t0;

      const evRes = await request.get(`${API_URL}/api/evidence?session_id=${encodeURIComponent(sessionId)}`);
      expect(evRes.ok()).toBe(true);
      const evBody = (await evRes.json()) as { items: { id: string }[] };
      const uniqueIds = new Set(evBody.items.map((e) => e.id));
      expect(evBody.items.length).toBe(expectedUniqueCount);
      expect(uniqueIds.size).toBe(expectedUniqueCount);
      expect(peakInFlight).toBeLessThanOrEqual(DEFAULT_UPLOAD_CONCURRENCY);
      expect(Object.keys(failuresByStatus)).toEqual([]);

      const jobsRes = await request.get(`${API_URL}/api/jobs`);
      const jobsBody = (await jobsRes.json()) as { items: { type: string; entity_id: string }[] };
      expect(jobsBody.items.filter((j) => j.entity_id === sessionId && j.type.includes("reconstruct"))).toEqual([]);

      const report = {
        dataset: "mixed-distinct-and-identical",
        sessionId,
        totalSelected: totalCount,
        distinctExpected: expectedUniqueCount,
        persistedUniqueCount: uniqueIds.size,
        totalBytes,
        elapsedMs,
        peakInFlight,
        failuresByStatus,
      };
      console.log("UPLOAD_STRESS_MIXED_REPORT:", JSON.stringify(report, null, 2));
      await testInfo.attach("upload-stress-mixed-report", {
        body: JSON.stringify(report, null, 2),
        contentType: "application/json",
      });
    } finally {
      fs.rmSync(tempDir, { recursive: true, force: true });
    }
  });

  test("realistic-media stress profile uploads camera-sized mixed formats with latency and capacity report", async ({
    page,
    request,
  }, testInfo) => {
    const profileEnabled =
      process.env.UPLOAD_STRESS_PROFILE === "realistic" || Boolean(process.env.UPLOAD_STRESS_DIR?.trim());
    test.skip(
      !profileEnabled,
      "Opt-in realistic profile only: run via `npm run test:e2e:upload-stress:realistic` or set UPLOAD_STRESS_PROFILE=realistic.",
    );

    test.setTimeout(30 * 60_000);
    assertLocalBackendEnv();

    const requestedCount = Number(process.env.UPLOAD_STRESS_COUNT ?? "100");
    const maxFiles = Number(process.env.UPLOAD_STRESS_MAX_FILES ?? String(MAX_FILES_PER_SESSION));
    const maxFileBytes = Number(process.env.UPLOAD_STRESS_MAX_FILE_BYTES ?? String(MAX_UPLOAD_BYTES));
    const maxTotalBytes = Number(process.env.UPLOAD_STRESS_MAX_TOTAL_BYTES ?? String(DEFAULT_MAX_TOTAL_STRESS_BYTES));
    const width = Number(process.env.UPLOAD_STRESS_WIDTH ?? "1920");
    const height = Number(process.env.UPLOAD_STRESS_HEIGHT ?? "1080");
    const requestedDuplicates = Number(
      process.env.UPLOAD_STRESS_DUPLICATES ?? String(Math.max(1, Math.floor(requestedCount * 0.1))),
    );

    const customDir = process.env.UPLOAD_STRESS_DIR?.trim() || "";
    const tempDir = fs.mkdtempSync(path.join(os.tmpdir(), "re-upload-stress-realistic-"));

    try {
      let candidatePaths: string[] = [];
      let dimensionsLabel = "user-supplied";
      let isSynthetic = false;

      if (customDir) {
        if (!fs.existsSync(customDir)) {
          throw new Error(`UPLOAD_STRESS_DIR does not exist: ${customDir}`);
        }
        candidatePaths = fs
          .readdirSync(customDir, { withFileTypes: true })
          .filter((e) => e.isFile())
          .map((e) => path.join(customDir, e.name))
          .sort()
          .slice(0, requestedCount);
      } else {
        isSynthetic = true;
        const dupCount = Math.max(0, Math.min(requestedCount - 1, requestedDuplicates));
        const gen = generateRealisticImageBatch(tempDir, {
          count: requestedCount,
          duplicates: dupCount,
          width,
          height,
        });
        candidatePaths = gen.filePaths;
        dimensionsLabel = gen.dimensionsLabel;
      }

      const inspected = inspectFiles(candidatePaths);
      const planStats = validateStressPlan(inspected.entries, {
        count: requestedCount,
        maxFiles,
        maxFileBytes,
        maxTotalBytes,
      });

      let inFlight = 0;
      let peakInFlight = 0;
      const failuresByStatus: Record<string, number> = {};
      const requestStartTimes = new WeakMap<object, number>();
      const latenciesMs: number[] = [];
      const uploadResponseIds = new Set<string>();

      page.on("request", (req) => {
        if (req.url().includes("/api/uploads") && req.method() === "POST") {
          inFlight += 1;
          if (inFlight > peakInFlight) peakInFlight = inFlight;
          requestStartTimes.set(req, Date.now());
        }
      });
      page.on("requestfinished", (req) => {
        if (req.url().includes("/api/uploads") && req.method() === "POST") {
          inFlight = Math.max(0, inFlight - 1);
          const started = requestStartTimes.get(req);
          if (typeof started === "number") latenciesMs.push(Date.now() - started);
        }
      });
      page.on("requestfailed", (req) => {
        if (req.url().includes("/api/uploads") && req.method() === "POST") {
          inFlight = Math.max(0, inFlight - 1);
          const key = req.failure()?.errorText || "network_error";
          failuresByStatus[key] = (failuresByStatus[key] ?? 0) + 1;
        }
      });
      page.on("response", async (res) => {
        if (res.url().includes("/api/uploads") && res.request().method() === "POST") {
          if (res.status() >= 400) {
            const key = `HTTP_${res.status()}`;
            failuresByStatus[key] = (failuresByStatus[key] ?? 0) + 1;
          } else {
            try {
              const body = (await res.json()) as { evidence_id?: string };
              if (body.evidence_id) uploadResponseIds.add(body.evidence_id);
            } catch {
              // ignore non-json
            }
          }
        }
      });

      await page.goto("/capture");
      await page.getByRole("button", { name: "Add Photographs" }).click();

      const sessionCreated = page.waitForResponse(
        (r) => r.url().endsWith("/api/sessions") && r.request().method() === "POST",
      );

      let peakRssMb: number | null = null;
      let peakVramMb: number | null = null;
      const metricsTimer = setInterval(async () => {
        try {
          const res = await fetch(`${API_URL}/api/system/process-metrics`);
          if (res.ok) {
            const m = (await res.json()) as { rss_mb?: number | null; vram_mb?: number | null };
            if (typeof m.rss_mb === "number") peakRssMb = Math.max(peakRssMb ?? 0, m.rss_mb);
            if (typeof m.vram_mb === "number") peakVramMb = Math.max(peakVramMb ?? 0, m.vram_mb);
          }
        } catch {
          // ignore sampling errors
        }
      }, 1000);

      const t0 = Date.now();
      await page.getByTestId("capture-photo-input").setInputFiles(candidatePaths);

      const sesRes = await sessionCreated;
      expect(sesRes.status()).toBe(201);
      const { id: sessionId } = (await sesRes.json()) as { id: string };

      const summary = page.getByTestId("upload-queue-summary");
      await expect(summary).toContainText(`${inspected.entries.length} file`, { timeout: 120_000 });
      await expect(summary).toContainText(`${inspected.entries.length} accepted`, { timeout: 25 * 60_000 });
      await expect(summary).toContainText(`${inspected.expectedUniqueCount} unique evidence`);
      if (inspected.duplicateCount > 0) {
        await expect(summary).toContainText(`${inspected.duplicateCount} deduplicated`);
      }
      await expect(page.getByTestId("retry-failed-btn")).toBeHidden();
      const elapsedMs = Date.now() - t0;

      const evRes = await request.get(`${API_URL}/api/evidence?session_id=${encodeURIComponent(sessionId)}`);
      expect(evRes.ok()).toBe(true);
      const evBody = (await evRes.json()) as {
        items: { id: string; size?: number; checksum?: string }[];
      };
      const verifiedRows = new Map<string, { size: number; checksum?: string }>();
      for (const row of evBody.items) {
        verifiedRows.set(row.id, { size: Number(row.size) || 0, checksum: row.checksum });
      }

      const listEvidenceCappedAt200 = evBody.items.length === 200 && inspected.expectedUniqueCount > 200;
      if (inspected.expectedUniqueCount <= 200) {
        expect(evBody.items.length).toBe(inspected.expectedUniqueCount);
      } else {
        // Backend `GET /api/evidence` currently applies `.limit(200)`; verify all remaining IDs via `GET /api/evidence/{id}`.
        expect(evBody.items.length).toBe(200);
        const missingIds = [...uploadResponseIds].filter((id) => !verifiedRows.has(id));
        for (let i = 0; i < missingIds.length; i += 10) {
          const chunk = missingIds.slice(i, i + 10);
          const rows = await Promise.all(
            chunk.map(async (id) => {
              const r = await request.get(`${API_URL}/api/evidence/${encodeURIComponent(id)}`);
              expect(r.ok()).toBe(true);
              return (await r.json()) as { id: string; session_id?: string; size?: number; checksum?: string };
            }),
          );
          for (const row of rows) {
            expect(row.session_id).toBe(sessionId);
            verifiedRows.set(row.id, { size: Number(row.size) || 0, checksum: row.checksum });
          }
        }
      }

      const uniqueChecksums = new Set(
        Array.from(verifiedRows.values())
          .map((r) => r.checksum)
          .filter(Boolean),
      );
      const totalStoredBytes = Array.from(verifiedRows.values()).reduce((acc, r) => acc + r.size, 0);

      expect(uploadResponseIds.size).toBe(inspected.expectedUniqueCount);
      expect(verifiedRows.size).toBe(inspected.expectedUniqueCount);
      expect(peakInFlight).toBeLessThanOrEqual(DEFAULT_UPLOAD_CONCURRENCY);
      expect(Object.keys(failuresByStatus)).toEqual([]);

      const jobsRes = await request.get(`${API_URL}/api/jobs`);
      expect(jobsRes.ok()).toBe(true);
      const jobsBody = (await jobsRes.json()) as { items: { type: string; entity_id: string }[] };
      const reconJobs = jobsBody.items.filter((j) => j.entity_id === sessionId && j.type.includes("reconstruct"));
      expect(reconJobs).toEqual([]);

      const memoryMb = await page.evaluate(() => {
        const mem = (performance as unknown as { memory?: { usedJSHeapSize: number } }).memory;
        return mem ? Number((mem.usedJSHeapSize / (1024 * 1024)).toFixed(2)) : null;
      });

      clearInterval(metricsTimer);
      const elapsedSec = Math.max(0.001, elapsedMs / 1000);
      const report = {
        profile: customDir ? "user-dir" : "realistic-synthetic",
        dataset: customDir ? `user-dir:${path.basename(customDir)}` : "generated-realistic-mixed (synthetic)",
        isSynthetic,
        dimensions: dimensionsLabel,
        formats: inspected.formats,
        sessionId,
        selectedCount: inspected.entries.length,
        acceptedCount: inspected.entries.length,
        uniqueEvidenceCount: verifiedRows.size,
        duplicateCount: inspected.duplicateCount,
        totalBytes: planStats.totalBytes,
        minFileBytes: planStats.minBytes,
        maxFileBytes: planStats.maxBytes,
        avgFileBytes: planStats.avgBytes,
        elapsedMs,
        filesPerSec: Number((inspected.entries.length / elapsedSec).toFixed(2)),
        mbPerSec: Number((planStats.totalBytes / (1024 * 1024) / elapsedSec).toFixed(2)),
        latencyMs: {
          p50: percentile(latenciesMs, 50),
          p95: percentile(latenciesMs, 95),
          max: latenciesMs.length > 0 ? Math.max(...latenciesMs) : 0,
        },
        peakInFlight,
        failuresByStatus,
        usedJSHeapSizeMB: memoryMb ?? "unavailable",
        peakBackendRssMb: peakRssMb ?? "unavailable",
        peakBackendVramMb: peakVramMb ?? "unavailable",
        backendPersisted: {
          rowCount: verifiedRows.size,
          listEvidenceReturned: evBody.items.length,
          listEvidenceCappedAt200,
          totalStoredBytes,
          uniqueChecksums: uniqueChecksums.size,
        },
        reconstructionJobCount: reconJobs.length,
      };
      console.log("UPLOAD_STRESS_REALISTIC_REPORT:", JSON.stringify(report, null, 2));
      await testInfo.attach("upload-stress-realistic-report", {
        body: JSON.stringify(report, null, 2),
        contentType: "application/json",
      });
    } finally {
      fs.rmSync(tempDir, { recursive: true, force: true });
    }
  });
});
