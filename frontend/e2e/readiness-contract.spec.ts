import { test, expect, type APIRequestContext } from "@playwright/test";
import { API_URL } from "./support";

async function createWorld(request: APIRequestContext, name: string): Promise<string> {
  const res = await request.post(`${API_URL}/api/worlds`, { data: { name } });
  expect(res.ok(), `POST /api/worlds -> ${res.status()}`).toBeTruthy();
  return ((await res.json()) as { id: string }).id;
}

const WORLD_STATUS_REFUSED = (worldId: string) => ({
  world_id: worldId,
  name: "Low Memory Test World",
  state: "FAILED",
  state_label: "Failed",
  in_progress: false,
  job: {
    id: "job-refused-1",
    status: "failed",
    stage: "reconstructing",
    session_id: "sess-refused-1",
    created_at: "2026-12-12T10:00:00Z",
  },
  has_model: false,
  model: null,
  last_run: null,
  evidence: [],
  evidence_summary: { count: 0, headline: null, quality: [], excluded: [] },
  guidance: [],
  capture_quality: null,
  versions: [],
  failure: {
    kind: "error",
    message:
      "admission refused: insufficient memory after waiting 30s: RAM: need 2500 MB + 768 MB reserve, 313 MB available",
    job_id: "job-refused-1",
  },
});

test("[UI-contract] low-memory admission refusal shows Resource refused, breakdown, and ReadinessPanel without Try again", async ({
  page,
  request,
}) => {
  const worldId = await createWorld(request, "Readiness Refusal Contract");

  await page.route(`**/api/worlds/${worldId}/status`, async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify(WORLD_STATUS_REFUSED(worldId)),
    });
  });
  await page.route("**/api/jobs/job-refused-1/stages", async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        items: [
          {
            name: "evidence_resolve",
            status: "succeeded",
            attempt: 1,
            duration_s: 0.2,
            warnings: [],
            error: null,
          },
          {
            name: "reconstruct",
            status: "failed",
            attempt: 1,
            duration_s: 30.1,
            warnings: [],
            error: "admission refused: insufficient memory after waiting 30s: RAM: need 2500 MB + 768 MB reserve, 313 MB available",
          },
        ],
      }),
    });
  });
  await page.route("**/api/system/tools", async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        colmap: {
          found: true,
          path: "C:\\tools\\colmap\\colmap.bat",
          source: "PATH",
          tried: [],
          warnings: [],
          saved_path: null,
          env_vars: [],
          settings_file: "tools.json",
          message: "Found on PATH",
        },
        video: { available: true, backend: "opencv", detail: "OpenCV 4.10" },
      }),
    });
  });
  await page.route("**/api/system/verification", async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        levels: ["verified"],
        external_pending_label: "pending",
        tally: { verified: 1 },
        runtime: [
          { name: "colmap", status: "AVAILABLE", detail: "C:\\tools\\colmap\\colmap.bat" },
          { name: "torch (MiDaS / Mask R-CNN)", status: "AVAILABLE", detail: "" },
        ],
      }),
    });
  });
  await page.route("**/api/system/workers", async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        queue_depth: 0,
        running: 0,
        terminal: { succeeded: 0, partial: 0, failed: 1, cancelled: 0 },
        stale_running: 0,
        live_workers: 0,
        oldest_queued_age_s: null,
        stale_after_s: 300,
      }),
    });
  });

  await page.goto(`/worlds/${worldId}`);

  await expect(page.getByTestId("reconstruction-state").first()).toHaveText(/Resource refused/i);
  await expect(page.getByTestId("retry-reconstruction")).toHaveCount(0);
  await expect(page.getByTestId("recheck-readiness")).toBeVisible();
  await expect(page.getByTestId("admission-breakdown")).toContainText("Required 2500 MB (+ 768 MB reserve)");
  await expect(page.getByTestId("admission-breakdown")).toContainText("Available 313 MB");
  await expect(page.getByTestId("failure-raw-diagnostic")).toContainText("admission refused: insufficient memory");
  await expect(page.getByTestId("earliest-failed-stage")).toContainText("reconstruct");

  await page.getByTestId("recheck-readiness").click();
  const panel = page.getByTestId("readiness-panel");
  await expect(panel).toBeVisible();
  await expect(page.getByTestId("readiness-ram-value")).toContainText("Need 2500 MB + 768 MB reserve · 313 MB available");
  await expect(page.getByTestId("readiness-disk-value")).toContainText("Not reported by backend");
  await expect(page.getByTestId("readiness-tools")).toContainText("COLMAP");
  await expect(page.getByTestId("readiness-runtime")).toContainText("torch (MiDaS / Mask R-CNN)");

  // Keyboard Escape closes the readiness panel
  await page.keyboard.press("Escape");
  await expect(panel).toBeHidden();
});

test("[UI-contract] readiness panel handles 403 permission-denied, 503 unavailable, and mobile viewport", async ({
  page,
  request,
}) => {
  const worldId = await createWorld(request, "Readiness Errors Contract");

  await page.setViewportSize({ width: 375, height: 812 });
  await page.route("**/api/system/tools", async (route) => {
    await route.fulfill({
      status: 403,
      contentType: "application/json",
      body: JSON.stringify({ detail: "System tools inspection is restricted to loopback clients." }),
    });
  });
  await page.route("**/api/system/verification", async (route) => {
    await route.fulfill({
      status: 503,
      contentType: "application/json",
      body: JSON.stringify({ detail: "Failed to reach the Reality Engine API" }),
    });
  });
  await page.route("**/api/system/workers", async (route) => {
    await route.fulfill({
      status: 503,
      contentType: "application/json",
      body: JSON.stringify({ detail: "Worker diagnostics unavailable" }),
    });
  });

  await page.goto(`/worlds/${worldId}`);
  await page.getByTestId("toggle-readiness-panel").click();

  const panel = page.getByTestId("readiness-panel");
  await expect(panel).toBeVisible();
  await expect(page.getByTestId("readiness-tools-error")).toContainText("Permission denied (HTTP 403)");
  await expect(page.getByTestId("readiness-runtime-error")).toContainText("Unavailable (HTTP 503)");
  await expect(page.getByTestId("readiness-workers-error")).toContainText("Unavailable (HTTP 503)");

  // Verify no horizontal overflow on mobile
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth + 2);
  expect(overflow).toBe(false);
});

test("[UI-contract] /reconstruct pre-flight readiness toggle and /worlds/[id]/pipeline admission alert", async ({
  page,
  request,
}) => {
  const worldId = await createWorld(request, "Pipeline & Reconstruct Readiness");

  await page.route(`**/api/worlds/${worldId}/status`, async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify(WORLD_STATUS_REFUSED(worldId)),
    });
  });
  await page.route("**/api/jobs/job-refused-1", async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        id: "job-refused-1",
        status: "failed",
        stage: "reconstructing",
        error: "admission refused: insufficient memory after waiting 30s: RAM: need 2500 MB + 768 MB reserve, 313 MB available",
        created_at: "2026-12-12T10:00:00Z",
      }),
    });
  });

  await page.goto("/reconstruct");
  await page.getByTestId("reconstruct-readiness-toggle").click();
  await expect(page.getByTestId("readiness-panel")).toBeVisible();

  await page.goto(`/worlds/${worldId}/pipeline`);
  await expect(page.getByTestId("pipeline-admission-alert")).toContainText("Resource refused:");
  await expect(page.getByTestId("readiness-panel")).toBeVisible();
});
