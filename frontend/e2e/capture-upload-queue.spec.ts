import { crc32 } from "node:zlib";
import { expect, test } from "@playwright/test";
import { API_URL } from "./support";

// Minimal valid 1x1 PNG (67 bytes) so real backend byte-sniffing accepts it without spawning COLMAP.
const TINY_PNG = Buffer.from(
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8/5+hHgAHggJ/PchI7wAAAABJRU5ErkJggg==",
  "base64",
);

/** Produces a valid 1x1 PNG with a unique tEXt chunk so real-backend SHA-256 deduplication treats each frame as distinct. */
function makeDistinctPng(label: string): Buffer {
  const textData = Buffer.concat([Buffer.from("Comment\0"), Buffer.from(label)]);
  const len = Buffer.alloc(4);
  len.writeUInt32BE(textData.length, 0);
  const type = Buffer.from("tEXt");
  const crcBuf = Buffer.alloc(4);
  crcBuf.writeUInt32BE(crc32(Buffer.concat([type, textData])) >>> 0, 0);
  const chunk = Buffer.concat([len, type, textData, crcBuf]);
  // Insert before the 12-byte IEND chunk at the end of TINY_PNG
  return Buffer.concat([TINY_PNG.subarray(0, TINY_PNG.length - 12), chunk, TINY_PNG.subarray(TINY_PNG.length - 12)]);
}

function makePngFixtures(count: number, prefix = "frame", distinct = false) {
  return Array.from({ length: count }, (_, i) => {
    const name = `${prefix}_${String(i).padStart(3, "0")}.png`;
    return {
      name,
      mimeType: "image/png",
      buffer: distinct ? makeDistinctPng(name) : TINY_PNG,
    };
  });
}

test("110-image upload queue enforces bounded concurrency, partial failure/retry, deduplication, and never auto-starts COLMAP", async ({
  page,
}) => {
  test.setTimeout(90_000);

  let reconStarted = false;
  await page.route("**/api/reconstructions", async (route) => {
    reconStarted = true;
    await route.abort();
  });
  await page.route("**/api/sessions/*/reconstruct", async (route) => {
    reconStarted = true;
    await route.abort();
  });

  await page.route("**/api/sessions", async (route) => {
    if (route.request().method() === "POST") {
      await route.fulfill({
        status: 201,
        contentType: "application/json",
        body: JSON.stringify({ id: "ses_stress_110", name: "Stress 110", status: "created" }),
      });
      return;
    }
    await route.continue();
  });

  let inFlight = 0;
  let maxInFlight = 0;
  const uploadedCounts: Record<string, number> = {};
  const failOnce = new Set(["frame_005.png", "frame_042.png", "frame_099.png"]);

  await page.route("**/api/uploads**", async (route) => {
    const body = route.request().postDataBuffer()?.toString("latin1") ?? "";
    const match = body.match(/filename="([^"]+)"/);
    const filename = match?.[1] ?? "unknown.png";

    inFlight += 1;
    maxInFlight = Math.max(maxInFlight, inFlight);
    uploadedCounts[filename] = (uploadedCounts[filename] ?? 0) + 1;

    await new Promise((r) => setTimeout(r, 15));
    inFlight -= 1;

    if (failOnce.has(filename)) {
      failOnce.delete(filename);
      await route.fulfill({
        status: 503,
        contentType: "application/json",
        body: JSON.stringify({ detail: "Simulated transient upload error" }),
      });
      return;
    }

    await route.fulfill({
      status: 201,
      contentType: "application/json",
      body: JSON.stringify({
        upload_id: `upl_${filename}`,
        evidence_id: `ev_${filename}`,
        job_id: `job_${filename}`,
        checksum: `sha_${filename}`,
      }),
    });
  });

  await page.goto("/capture");
  await page.getByRole("button", { name: "Add Photographs" }).click();

  const input = page.getByTestId("capture-photo-input");
  await input.setInputFiles(makePngFixtures(110));

  const summary = page.getByTestId("upload-queue-summary");
  await expect(summary).toContainText("110 files", { timeout: 45_000 });
  await expect(summary).toContainText("107 accepted", { timeout: 45_000 });
  await expect(summary).toContainText("3 failed");

  expect(maxInFlight).toBeLessThanOrEqual(4);
  expect(maxInFlight).toBeGreaterThanOrEqual(2);
  expect(reconStarted).toBe(false);

  // Retry ONLY the 3 failed files; the 107 accepted files must not be re-uploaded
  const retryBtn = page.getByTestId("retry-failed-btn");
  await expect(retryBtn).toContainText("Retry failed (3)");
  await retryBtn.click();

  await expect(summary).toContainText("110 accepted", { timeout: 30_000 });
  await expect(page.getByTestId("upload-queue-panel")).toContainText("110 of 110 files uploaded");
  await expect(page.getByRole("progressbar")).toHaveCount(0);
  expect(uploadedCounts["frame_000.png"]).toBe(1);
  expect(uploadedCounts["frame_005.png"]).toBe(2);
  expect(uploadedCounts["frame_042.png"]).toBe(2);
  expect(uploadedCounts["frame_099.png"]).toBe(2);
  expect(reconStarted).toBe(false);

  // Re-selecting a subset of already-queued files must skip duplicates
  await input.setInputFiles(makePngFixtures(5));
  await expect(page.getByText("5 duplicate files skipped")).toBeVisible();
  expect(uploadedCounts["frame_000.png"]).toBe(1);
});

test("cancelling in-flight uploads preserves accepted evidence and allows resuming", async ({ page }) => {
  await page.route("**/api/sessions", async (route) => {
    if (route.request().method() === "POST") {
      await route.fulfill({
        status: 201,
        contentType: "application/json",
        body: JSON.stringify({ id: "ses_cancel_test", name: "Cancel Test", status: "created" }),
      });
      return;
    }
    await route.continue();
  });

  let count = 0;
  await page.route("**/api/uploads**", async (route) => {
    count += 1;
    await new Promise((r) => setTimeout(r, count <= 4 ? 10 : 120));
    await route.fulfill({
      status: 201,
      contentType: "application/json",
      body: JSON.stringify({
        upload_id: `upl_${count}`,
        evidence_id: `ev_${count}`,
        job_id: `job_${count}`,
        checksum: `sha_${count}`,
      }),
    });
  });

  await page.goto("/capture");
  await page.getByRole("button", { name: "Add Photographs" }).click();
  await page.getByTestId("capture-photo-input").setInputFiles(makePngFixtures(24, "cancel"));

  const cancelBtn = page.getByTestId("cancel-uploads-btn");
  await expect(cancelBtn).toBeVisible();
  await page.waitForTimeout(80);
  await cancelBtn.click();

  const summary = page.getByTestId("upload-queue-summary");
  await expect(summary).toContainText(/cancelled/);
  await expect(page.getByTestId("retry-failed-btn")).toBeVisible();

  await page.getByTestId("retry-failed-btn").click();
  await expect(summary).toContainText("24 accepted", { timeout: 30_000 });
});

test("real backend upload session stores valid PNGs, rejects .txt, and does not auto-launch reconstruction", async ({
  page,
  request,
}) => {
  await page.goto("/capture");
  await page.getByRole("button", { name: "Add Photographs" }).click();

  const sessionCreated = page.waitForResponse(
    (r) => r.url().endsWith("/api/sessions") && r.request().method() === "POST",
  );

  await page.getByTestId("capture-photo-input").setInputFiles([
    ...makePngFixtures(5, "real", true),
    { name: "notes.txt", mimeType: "text/plain", buffer: Buffer.from("not an image") },
  ]);

  const sesRes = await sessionCreated;
  expect(sesRes.status()).toBe(201);
  const { id: sessionId } = (await sesRes.json()) as { id: string };

  const summary = page.getByTestId("upload-queue-summary");
  await expect(summary).toContainText("6 files", { timeout: 30_000 });
  await expect(summary).toContainText("5 accepted", { timeout: 30_000 });
  await expect(summary).toContainText("1 rejected");

  // Verify real backend persisted exactly 5 Evidence rows for this session and queued no reconstruction job
  const evRes = await request.get(`${API_URL}/api/evidence?session_id=${encodeURIComponent(sessionId)}`);
  expect(evRes.ok()).toBe(true);
  const evBody = (await evRes.json()) as { items: unknown[] };
  expect(evBody.items.length).toBe(5);

  const jobsRes = await request.get(`${API_URL}/api/jobs`);
  const jobsBody = (await jobsRes.json()) as { items: { type: string; entity_id: string }[] };
  const reconJobs = jobsBody.items.filter((j) => j.entity_id === sessionId && j.type.includes("reconstruct"));
  expect(reconJobs).toEqual([]);
});

test("concurrent byte-identical uploads deduplicate to one canonical evidence row without retries", async ({
  page,
  request,
}) => {
  await page.goto("/capture");
  await page.getByRole("button", { name: "Add Photographs" }).click();

  let uploadCalls = 0;
  const uploadResponses: { status: number; evidence_id?: string; deduplicated?: boolean }[] = [];

  page.on("request", (req) => {
    if (req.url().includes("/api/uploads") && req.method() === "POST") {
      uploadCalls += 1;
    }
  });
  page.on("response", async (res) => {
    if (res.url().includes("/api/uploads") && res.request().method() === "POST") {
      try {
        const body = (await res.json()) as { evidence_id?: string; deduplicated?: boolean };
        uploadResponses.push({ status: res.status(), evidence_id: body.evidence_id, deduplicated: body.deduplicated });
      } catch {
        uploadResponses.push({ status: res.status() });
      }
    }
  });

  const sessionCreated = page.waitForResponse(
    (r) => r.url().endsWith("/api/sessions") && r.request().method() === "POST",
  );

  // 4 distinct filenames with identical bytes trigger concurrent checksum dedup on real SQLite backend
  await page.getByTestId("capture-photo-input").setInputFiles(makePngFixtures(4, "ident", false));
  const sesRes = await sessionCreated;
  expect(sesRes.status()).toBe(201);
  const { id: sessionId } = (await sesRes.json()) as { id: string };

  const summary = page.getByTestId("upload-queue-summary");
  await expect(summary).toContainText("4 files", { timeout: 30_000 });
  await expect(summary).toContainText("4 accepted", { timeout: 30_000 });
  await expect(summary).toContainText("1 unique evidence");
  await expect(summary).toContainText("3 deduplicated");
  await expect(page.getByTestId("retry-failed-btn")).toBeHidden();
  expect(uploadCalls).toBe(4);

  expect(uploadResponses.length).toBe(4);
  expect(uploadResponses.every((r) => r.status === 201)).toBe(true);
  const canonicalId = uploadResponses[0]?.evidence_id;
  expect(typeof canonicalId).toBe("string");
  expect(canonicalId?.startsWith("ev_")).toBe(true);
  expect(uploadResponses.every((r) => r.evidence_id === canonicalId)).toBe(true);
  expect(uploadResponses.filter((r) => r.deduplicated === true).length).toBe(3);

  // Verify every item row displays the canonical evidence_id
  for (let i = 0; i < 4; i += 1) {
    const row = page.getByTestId(`upload-item-ident_${String(i).padStart(3, "0")}.png`);
    await expect(row).toContainText(canonicalId!);
  }

  // Real backend deduplicates by checksum within session -> exactly 1 canonical Evidence row
  const evRes = await request.get(`${API_URL}/api/evidence?session_id=${encodeURIComponent(sessionId)}`);
  expect(evRes.ok()).toBe(true);
  const evBody = (await evRes.json()) as { items: { id: string }[] };
  expect(evBody.items.length).toBe(1);
  expect(evBody.items[0]?.id).toBe(canonicalId);
});

test("genuine 500 and network failures remain visibly failed and retry only failed items", async ({ page }) => {
  await page.route("**/api/sessions", async (route) => {
    if (route.request().method() === "POST") {
      await route.fulfill({
        status: 201,
        contentType: "application/json",
        body: JSON.stringify({ id: "ses_fail_500", name: "Failure Test", status: "created" }),
      });
      return;
    }
    await route.continue();
  });

  const uploadedCounts: Record<string, number> = {};
  const fail500Once = new Set(["err_001.png"]);
  const failNetOnce = new Set(["err_002.png"]);

  await page.route("**/api/uploads**", async (route) => {
    const body = route.request().postDataBuffer()?.toString("latin1") ?? "";
    const match = body.match(/filename="([^"]+)"/);
    const filename = match?.[1] ?? "unknown.png";
    uploadedCounts[filename] = (uploadedCounts[filename] ?? 0) + 1;

    if (fail500Once.has(filename)) {
      fail500Once.delete(filename);
      await route.fulfill({
        status: 500,
        contentType: "application/json",
        body: JSON.stringify({ detail: "Simulated 500 internal error" }),
      });
      return;
    }
    if (failNetOnce.has(filename)) {
      failNetOnce.delete(filename);
      await route.abort("failed");
      return;
    }

    const isDedup = filename === "err_003.png";
    await route.fulfill({
      status: 201,
      contentType: "application/json",
      body: JSON.stringify({
        upload_id: `upl_${filename}`,
        evidence_id: isDedup ? "ev_err_000.png" : `ev_${filename}`,
        job_id: `job_${filename}`,
        checksum: `sha_${filename}`,
        deduplicated: isDedup,
      }),
    });
  });

  await page.goto("/capture");
  await page.getByRole("button", { name: "Add Photographs" }).click();
  await page.getByTestId("capture-photo-input").setInputFiles(makePngFixtures(4, "err", true));

  const summary = page.getByTestId("upload-queue-summary");
  await expect(summary).toContainText("4 files", { timeout: 15_000 });
  await expect(summary).toContainText("2 accepted", { timeout: 15_000 });
  await expect(summary).toContainText("1 unique evidence");
  await expect(summary).toContainText("1 deduplicated");
  await expect(summary).toContainText("2 failed");

  await expect(page.getByTestId("upload-item-err_001.png")).toContainText("failed");
  await expect(page.getByTestId("upload-item-err_002.png")).toContainText("failed");
  await expect(page.getByTestId("upload-item-err_003.png")).toContainText("accepted · deduplicated");

  const retryBtn = page.getByTestId("retry-failed-btn");
  await expect(retryBtn).toContainText("Retry failed (2)");
  await retryBtn.click();

  await expect(summary).toContainText("4 accepted", { timeout: 15_000 });
  await expect(summary).toContainText("3 unique evidence");
  expect(uploadedCounts["err_000.png"]).toBe(1);
  expect(uploadedCounts["err_003.png"]).toBe(1);
  expect(uploadedCounts["err_001.png"]).toBe(2);
  expect(uploadedCounts["err_002.png"]).toBe(2);
});

test("leaving Capture while a job runs and coming back shows the same job", async ({ page }) => {
  // the server is the only memory: the page must find the job again without anything it kept itself
  await page.route(/\/api\/sessions(\?.*)?$/, (route) =>
    route.fulfill({
      json: { items: [{ id: "ses_e2e", name: "Kitchen capture", status: "processing", world_id: null, coordinate_reference_system: "local", created_at: null, captured_at: null, uploaded_at: null, processing_started_at: null, processing_completed_at: null, location: null, evidence_count: 3 }] },
    }),
  );
  await page.route(/\/api\/jobs(\?.*)?$/, (route) =>
    route.fulfill({
      json: { items: [{ id: "job_e2e", type: "reconstruct", entity_type: "session", entity_id: "ses_e2e", status: "running", stage: "registration", attempts: 1, error: null, worker_id: null }] },
    }),
  );

  await page.goto("/capture");
  const job = page.getByTestId("running-job");
  await expect(job).toContainText("job_e2e");
  await expect(job).toContainText("Kitchen capture");

  await page.goto("/worlds");
  await page.goBack();
  await expect(job).toContainText("job_e2e");

  await page.reload();
  await expect(job).toContainText("job_e2e");
});

test("photos uploaded for a chosen world land in a session attached to that world (QA03)", async ({ page, request }) => {
  const world = await request.post(`${API_URL}/api/worlds`, { data: { name: `Attach ${Date.now()}` } });
  const { id: worldId } = (await world.json()) as { id: string };

  await page.goto(`/capture?world=${worldId}`);
  await page.getByRole("button", { name: "Add Photographs" }).click();
  await page.getByTestId("capture-photo-input").setInputFiles(makePngFixtures(2, "attach", true));
  await expect(page.getByTestId("start-reconstruction-btn")).toBeVisible();

  const sessions = await request.get(`${API_URL}/api/sessions?world_id=${worldId}`);
  expect(((await sessions.json()) as { items: unknown[] }).items).toHaveLength(1);
});
