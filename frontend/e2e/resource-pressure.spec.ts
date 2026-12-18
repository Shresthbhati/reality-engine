import { test, expect } from "@playwright/test";

test("Pipeline view displays measured RAM, whole-device VRAM estimate, missing VRAM, and stale readings", async ({ page }) => {
  const worldId = "world-res-1";
  const jobId = "job-res-1";
  let statusCalls = 0;

  await page.route(`**/api/worlds/${worldId}/status`, async (route) =>
    route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        world_id: worldId,
        name: "Resource Test World",
        state: "RECONSTRUCTING",
        state_label: "Reconstructing",
        in_progress: true,
        job: { id: jobId, status: "running", stage: "reconstruct", session_id: "sess-1", created_at: "2026-12-18T10:00:00Z" },
        has_model: false,
        model: null,
      }),
    }),
  );

  await page.route(`**/api/jobs/${jobId}`, async (route) =>
    route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        id: jobId,
        type: "RECONSTRUCT_SESSION",
        status: "running",
        stage: "reconstruct",
        attempts: 1,
        error: null,
        worker_id: "w-1",
        entity_type: "session",
        entity_id: "sess-1",
        created_at: "2026-12-18T10:00:00Z",
        started_at: "2026-12-18T10:00:01Z",
        completed_at: null,
      }),
    }),
  );

  await page.route("**/api/status", async (route) => {
    statusCalls += 1;
    if (statusCalls === 1) {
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
          ram: { available_mb: 4096, total_mb: 16384, process_rss_mb: null },
          vram: { free_mb: null, total_mb: null, source: "unknown", scope: "unavailable" },
        },
      }),
    });
  });

  await page.goto(`/worlds/${worldId}/pipeline`);
  const panel = page.getByTestId("resource-pressure");
  await expect(panel).toBeVisible();
  await expect(panel).toContainText("RAM: 1.2 GB / 16.0 GB free");
  await expect(panel).toContainText("VRAM: 3.0 GB / 8.0 GB free");
  await expect(panel).toContainText("Whole-device estimate / upper bound via nvidia-smi");

  await panel.getByRole("button", { name: "Refresh memory readings" }).click();
  await expect(panel).toContainText("VRAM: Unavailable");
  await expect(panel.getByTestId("resource-pressure-stale")).toBeVisible();
});
