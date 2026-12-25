import { test, expect } from "@playwright/test";
import { API_URL } from "./support";

test("API-backed integration: real FastAPI /api/status resources flow through Next.js proxy to UI", async ({
  page,
  request,
}) => {
  test.setTimeout(90_000);
  // 1. Seed a real world + session + failed/stopped reconstruction in the isolated FastAPI DB
  const wRes = await request.post(`${API_URL}/api/worlds`, {
    data: { name: `Resource Integration ${Date.now()}` },
  });
  expect(wRes.ok()).toBeTruthy();
  const { id: worldId } = (await wRes.json()) as { id: string };

  const sRes = await request.post(`${API_URL}/api/sessions`, {
    data: { name: "Resource Integration Session" },
  });
  expect(sRes.ok()).toBeTruthy();
  const { id: sessionId } = (await sRes.json()) as { id: string };

  expect((await request.post(`${API_URL}/api/worlds/${worldId}/attach/${sessionId}`)).ok()).toBeTruthy();
  const rRes = await request.post(`${API_URL}/api/sessions/${sessionId}/reconstruct`);
  expect(rRes.ok()).toBeTruthy();
  const { job_id: jobId } = (await rRes.json()) as { job_id: string };

  // Wait for the job to reach a state where ResourcePressurePanel renders (running or failed)
  await expect
    .poll(async () => {
      const j = (await (await request.get(`${API_URL}/api/jobs/${jobId}`)).json()) as { status: string };
      return j.status;
    })
    .toMatch(/queued|running|failed|partial|succeeded/);

  // Verify the real Next.js proxy /api/status returns measured resources
  const proxyStatus = await page.request.get("/api/status");
  expect(proxyStatus.ok()).toBeTruthy();
  const statusJson = (await proxyStatus.json()) as {
    resources?: {
      measured_at?: string;
      ram?: { available_mb: number | null; total_mb: number | null };
      vram?: { scope: string; free_mb: number | null };
    };
  };
  expect(statusJson.resources?.measured_at).toBeTruthy();
  expect(statusJson.resources?.ram).toBeDefined();
  expect(["whole_device", "unavailable"]).toContain(statusJson.resources?.vram?.scope);

  // Visit the real pipeline page (no route mocks!) and verify real resource readings render
  await page.goto(`/worlds/${worldId}/pipeline`);
  const panel = page.getByTestId("resource-pressure");
  await expect(panel).toBeVisible();
  await expect(panel).toContainText(/RAM: (\d+(\.\d+)? (GB|MB)|Not measured)/);
  await expect(panel).toContainText(/VRAM: (\d+(\.\d+)? (GB|MB)|Unavailable)/);

  // Keyboard access: focus Refresh button and trigger via Enter
  const refreshBtn = panel.getByRole("button", { name: "Refresh memory readings" });
  await refreshBtn.focus();
  await expect(refreshBtn).toBeFocused();
  const [refreshResp] = await Promise.all([
    page.waitForResponse((r) => r.url().includes("/api/status") && r.request().method() === "GET"),
    page.keyboard.press("Enter"),
  ]);
  expect(refreshResp.ok()).toBeTruthy();
});

test("Controlled fixtures: admitted, deferred, refused, recovered, stale, unavailable, and mobile layout", async ({
  page,
}) => {
  test.setTimeout(90_000);
  const worldId = "world-res-states";
  const jobId = "job-res-states";

  let jobScenario: "deferred" | "admitted" | "refused" | "recovered" = "deferred";
  let statusScenario: "healthy" | "stale_unavailable" = "healthy";

  await page.route(`**/api/worlds/${worldId}/status`, async (route) => {
    const isFailed = jobScenario === "refused";
    const adm =
      jobScenario === "deferred"
        ? {
            state: "deferred",
            stage: "reconstruct",
            reason: "RAM: need 2500 MB + 768 MB reserve, 1100 MB available",
            waited_s: 4.0,
            free_vram_mb: 3072,
            vram_scope: "whole_device",
          }
        : jobScenario === "refused"
          ? {
              state: "refused",
              stage: "reconstruct",
              reason: "insufficient memory after waiting 30s",
              waited_s: 30.0,
              free_vram_mb: 512,
              vram_scope: "whole_device",
            }
          : {
              state: "admitted",
              stage: "reconstruct",
              reason: "admitted after waiting 6s for memory",
              waited_s: 6.0,
              free_vram_mb: 4096,
              vram_scope: "whole_device",
            };

    return route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        world_id: worldId,
        name: "Resource States World",
        state: isFailed ? "FAILED" : "RECONSTRUCTING",
        state_label: isFailed ? "Failed" : "Reconstructing",
        in_progress: !isFailed,
        job: {
          id: jobId,
          status: jobScenario === "recovered" ? "queued" : isFailed ? "failed" : "running",
          stage: jobScenario === "deferred" ? "deferred_memory:reconstruct" : "reconstruct",
          session_id: "sess-res",
          admission: jobScenario === "recovered" ? null : adm,
          created_at: "2026-12-18T10:00:00Z",
        },
        has_model: false,
        model: null,
      }),
    });
  });

  await page.route(`**/api/jobs/${jobId}`, async (route) => {
    const status =
      jobScenario === "refused" ? "failed" : jobScenario === "recovered" ? "queued" : "running";
    return route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        id: jobId,
        type: "RECONSTRUCT_SESSION",
        status,
        stage: jobScenario === "deferred" ? "deferred_memory:reconstruct" : "reconstruct",
        attempts: 1,
        error: jobScenario === "refused" ? "RuntimeError: admission refused" : null,
        worker_id: jobScenario === "recovered" ? null : "w-1",
        entity_type: "session",
        entity_id: "sess-res",
        admission:
          jobScenario === "deferred"
            ? {
                state: "deferred",
                stage: "reconstruct",
                reason: "RAM: need 2500 MB + 768 MB reserve, 1100 MB available",
                waited_s: 4.0,
                free_vram_mb: 3072,
                vram_scope: "whole_device",
              }
            : jobScenario === "refused"
              ? {
                  state: "refused",
                  stage: "reconstruct",
                  reason: "insufficient memory after waiting 30s",
                  waited_s: 30.0,
                  free_vram_mb: 512,
                  vram_scope: "whole_device",
                }
              : jobScenario === "admitted"
                ? {
                    state: "admitted",
                    stage: "reconstruct",
                    reason: "admitted after waiting 6s for memory",
                    waited_s: 6.0,
                    free_vram_mb: 4096,
                    vram_scope: "whole_device",
                  }
                : null,
        payload: jobScenario === "recovered" ? { recovered_from: "stale" } : null,
        created_at: "2026-12-18T10:00:00Z",
        started_at: "2026-12-18T10:00:01Z",
        completed_at: null,
      }),
    });
  });

  await page.route("**/api/status", async (route) => {
    if (statusScenario === "healthy") {
      return route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          database: "ok",
          worker: "running",
          counts: { sessions: 1, evidence: 1, jobs: 1 },
          backends: { reconstruction: true },
          resources: {
            measured_at: new Date().toISOString(),
            ram: { available_mb: 1200, total_mb: 16384, process_rss_mb: 2400 },
            vram: { free_mb: 3072, total_mb: 8192, source: "nvidia-smi", scope: "whole_device" },
          },
        }),
      });
    }
    return route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        database: "ok",
        worker: "running",
        counts: { sessions: 1, evidence: 1, jobs: 1 },
        backends: { reconstruction: true },
        resources: {
          measured_at: new Date(Date.now() - 90_000).toISOString(),
          ram: { available_mb: null, total_mb: null, process_rss_mb: null },
          vram: { free_mb: null, total_mb: null, source: "unknown", scope: "unavailable" },
        },
      }),
    });
  });

  // Mobile viewport responsiveness check
  await page.setViewportSize({ width: 375, height: 812 });
  await page.goto(`/worlds/${worldId}/pipeline`);

  const panel = page.getByTestId("resource-pressure");
  await expect(panel).toBeVisible();
  await expect(panel).toContainText("RAM: 1.2 GB / 16.0 GB free");
  await expect(panel).toContainText("VRAM: 3.0 GB / 8.0 GB free");
  await expect(panel).toContainText("Whole-device estimate / upper bound via nvidia-smi");
  await expect(panel.getByTestId("resource-admission-state")).toContainText("Deferred at reconstruct");
  await expect(panel.getByTestId("resource-admission-state")).toContainText("VRAM is whole-device estimate");

  const mobileOverflow = await page.evaluate(
    () => document.documentElement.scrollWidth - document.documentElement.clientWidth,
  );
  expect(mobileOverflow).toBeLessThanOrEqual(0);

  // Transition to Admitted + Stale/Unavailable readings via Refresh
  jobScenario = "admitted";
  statusScenario = "stale_unavailable";
  await page.reload();
  await expect(panel).toContainText("RAM: Not measured");
  await expect(panel).toContainText("VRAM: Unavailable");
  await expect(panel.getByTestId("resource-pressure-stale")).toBeVisible();
  await expect(panel.getByTestId("resource-admission-state")).toContainText("Admitted at reconstruct after waiting 6s");

  // Transition to Refused
  jobScenario = "refused";
  await page.reload();
  await expect(panel.getByTestId("resource-admission-state")).toContainText("Memory admission refused at reconstruct");

  // Transition to Recovered
  jobScenario = "recovered";
  await page.reload();
  await expect(panel.getByTestId("resource-recovered-state")).toContainText("Recovered from stale; queued for retry");
});
