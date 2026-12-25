import { test, expect } from "@playwright/test";
import { noHorizontalScroll, seed } from "./support";

/**
 * UI-contract coverage (uses controlled API responses via page.route; does NOT
 * run the real COLMAP/MiDaS engine). Covers earliest-failed-stage diagnostics,
 * large evidence-list pagination, and mobile/keyboard workflows in Studio.
 */

test("UI-contract: earliest failed stage, COLMAP recovery link, and never-success failure state", async ({ page }) => {
  const { worldId } = seed();

  await page.route(`**/api/worlds/${worldId}/status`, (route) =>
    route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        world_id: worldId,
        name: "Failed Room",
        state: "FAILED",
        state_label: "Failed",
        in_progress: false,
        has_model: false,
        model: null,
        evidence: [],
        evidence_summary: { count: 4, headline: "4 photos", quality: [], excluded: [] },
        guidance: [{ kind: "engine", message: "COLMAP executable not found.", basis: "system_probe" }],
        versions: [],
        job: { id: "job_fail_1", status: "failed", stage: "sparse_sfm", session_id: "sess_fail_1", created_at: null },
        failure: { kind: "engine_unavailable", message: "COLMAP executable was not found", job_id: "job_fail_1" },
      }),
    }),
  );

  await page.route("**/api/jobs/job_fail_1/stages", (route) =>
    route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        items: [
          { name: "ingest", status: "succeeded", attempt: 1, duration_s: 0.4, warnings: [], error: null },
          { name: "depth_priors", status: "degraded", attempt: 1, duration_s: 1.2, warnings: ["CPU fallback"], error: null },
          { name: "sparse_sfm", status: "failed", attempt: 1, duration_s: 0.1, warnings: [], error: "COLMAP executable not found" },
          { name: "dense_mvs", status: "skipped", attempt: 1, duration_s: null, warnings: [], error: null },
        ],
      }),
    }),
  );

  await page.goto(`/worlds/${worldId}`);
  const earliest = page.getByTestId("earliest-failed-stage");
  await expect(earliest).toBeVisible();
  await expect(earliest).toContainText("sparse_sfm");
  await expect(earliest).toContainText("COLMAP executable not found");
  await expect(page.getByRole("link", { name: "Check Reconstruction Tools" })).toBeVisible();
  await expect(page.getByTestId("retry-reconstruction")).toBeVisible();
  await expect(page.getByTestId("reconstruction-state").first()).toContainText("Failed");
});

test("UI-contract: large evidence list paginates at 50 items without dropping count", async ({ page }) => {
  const { worldId } = seed();
  const evidence = Array.from({ length: 120 }, (_, i) => ({
    id: `ev_${i}`,
    name: `IMG_${String(i).padStart(4, "0")}.jpg`,
    type: "photo",
    size: 1024,
    session_id: "sess_big",
    evidence_class: "photo",
    class_basis: "exif",
    used_for_geometry: true,
    registered: true,
    contribution: "new_view",
    in_current_model: true,
  }));

  await page.route(`**/api/worlds/${worldId}/status`, (route) =>
    route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        world_id: worldId,
        name: "Large Evidence Room",
        state: "READY_TO_INSPECT",
        state_label: "Ready to inspect",
        in_progress: false,
        has_model: false,
        model: null,
        evidence,
        evidence_summary: { count: 120, headline: "120 photos", quality: [], excluded: [] },
        guidance: [],
        versions: [],
        job: null,
        failure: null,
      }),
    }),
  );

  await page.goto(`/worlds/${worldId}`);
  await page.getByRole("button", { name: /120 images/i }).click();
  await expect(page.getByText("IMG_0000.jpg")).toBeVisible();
  await expect(page.getByText("IMG_0050.jpg")).toHaveCount(0);

  const showMore = page.getByTestId("show-more-evidence");
  await expect(showMore).toContainText("Show 50 more (70 remaining)");
  await showMore.click();
  await expect(page.getByText("IMG_0050.jpg")).toBeVisible();
  await expect(showMore).toContainText("Show 20 more (20 remaining)");
});

test("UI-contract: mobile viewport Studio tabs and ExportPanel Escape key + width", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  const { worldId } = seed();

  await page.goto(`/worlds/${worldId}`);
  await expect(page.getByTestId("mobile-pane-scene")).toBeVisible();
  await expect(page.getByTestId("mobile-pane-details")).toBeVisible();
  await noHorizontalScroll(page);

  await page.getByTestId("mobile-pane-scene").click();
  await expect(page.getByTestId("mobile-pane-scene")).toHaveAttribute("aria-selected", "true");
  await noHorizontalScroll(page);

  // Open ExportPanel and verify it fits within 390px and closes on Escape
  await page.getByTestId("mobile-pane-view").click();
  await page.evaluate(() => window.dispatchEvent(new Event("open-export-panel")));
  const exportDialog = page.getByRole("dialog", { name: "Universal Exporter" });
  await expect(exportDialog).toBeVisible();
  const box = await exportDialog.boundingBox();
  expect(box).not.toBeNull();
  expect(box!.width).toBeLessThanOrEqual(390);
  await page.keyboard.press("Escape");
  await expect(exportDialog).toBeHidden();
});
