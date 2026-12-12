import { test, expect } from "@playwright/test";
import { seed } from "./support";

/**
 * UI-contract coverage (uses controlled API responses via page.route; does NOT
 * run the real COLMAP/MiDaS engine). Covers local-path validation & refusal,
 * COLMAP settings states, and reconstruction progress/cancel/retry UI states.
 */

test("UI-contract: local-path import validates empty input and surfaces 404/422 refusals", async ({ page }) => {
  await page.goto("/reconstruct");
  await page.getByText("Import a folder or video from this computer").click();

  // Empty path is refused client-side without hitting the API
  await page.getByTestId("local-path-submit").click();
  await expect(page.getByRole("alert").filter({ hasText: "Enter a folder or video path on this computer." })).toBeVisible();

  // 422 no-media refusal from backend
  await page.route("**/api/reconstructions/from-path", (route) =>
    route.fulfill({
      status: 422,
      contentType: "application/json",
      body: JSON.stringify({ detail: "no photos or videos under C:\\empty" }),
    }),
  );
  await page.getByTestId("local-path-input").fill("C:\\empty");
  await page.getByTestId("local-path-submit").click();
  await expect(page.getByRole("alert").filter({ hasText: "no photos or videos under C:\\empty" })).toBeVisible();
});

test("UI-contract: /settings renders COLMAP found/not-found states and surfaces PUT 422 refusal", async ({ page }) => {
  await page.route("**/api/system/tools", (route) =>
    route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        colmap: {
          found: false,
          path: null,
          source: "not_found",
          tried: ["C:\\Program Files\\COLMAP\\colmap.exe", "PATH"],
          warnings: [],
          saved_path: null,
          env_vars: ["COLMAP_BIN"],
          settings_file: "tools.json",
          message: "COLMAP executable was not found.",
        },
        video: { available: true, backend: "opencv", detail: "OpenCV VideoCapture ready" },
      }),
    }),
  );

  await page.goto("/settings");
  await expect(page.getByTestId("colmap-status")).toHaveText("not found");
  await expect(page.getByText("Looked in:")).toBeVisible();
  await expect(page.getByTestId("video-status")).toContainText("Video: opencv");

  await page.route("**/api/system/tools/colmap", (route) =>
    route.fulfill({
      status: 422,
      contentType: "application/json",
      body: JSON.stringify({ detail: "COLMAP path does not exist: C:\\bad\\colmap.exe" }),
    }),
  );
  await page.getByTestId("colmap-path-input").fill("C:\\bad\\colmap.exe");
  await page.getByRole("button", { name: "Save" }).click();
  await expect(page.getByRole("alert").filter({ hasText: "COLMAP path does not exist" })).toBeVisible();
});

test("UI-contract: Studio reconstruction progress, cancel, and retry states", async ({ page }) => {
  const { worldId } = seed();
  let phase: "running" | "cancelled" | "retried" = "running";

  await page.route(`**/api/worlds/${worldId}/status`, (route) => {
    const base = {
      world_id: worldId,
      name: "Contract Room",
      has_model: false,
      model: null,
      evidence: [],
      evidence_summary: { count: 4, headline: "4 photos", quality: [], excluded: [] },
      guidance: [],
      versions: [],
    };
    if (phase === "running") {
      return route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          ...base,
          state: "ANALYZING",
          state_label: "Analysing photos",
          in_progress: true,
          job: { id: "job_ui_1", status: "running", stage: "analyzing_evidence", session_id: "sess_ui_1", created_at: null },
          failure: null,
        }),
      });
    }
    if (phase === "cancelled") {
      return route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          ...base,
          state: "CANCELLED",
          state_label: "Cancelled",
          in_progress: false,
          job: { id: "job_ui_1", status: "cancelled", stage: null, session_id: "sess_ui_1", created_at: null },
          failure: { kind: "cancelled", message: null, job_id: "job_ui_1" },
        }),
      });
    }
    return route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        ...base,
        state: "RECONSTRUCTING",
        state_label: "Reconstructing",
        in_progress: true,
        job: { id: "job_ui_2", status: "running", stage: "committing_version", session_id: "sess_ui_1", created_at: null },
        failure: null,
      }),
    });
  });

  await page.route("**/api/jobs/job_ui_*/stages", (route) =>
    route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ stages: [] }) }),
  );
  await page.route("**/api/jobs/job_ui_1/cancel", (route) => {
    phase = "cancelled";
    return route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ id: "job_ui_1", status: "cancelled" }) });
  });
  await page.route("**/api/sessions/sess_ui_1/reconstruct", (route) => {
    phase = "retried";
    return route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ job_id: "job_ui_2" }) });
  });

  await page.goto(`/worlds/${worldId}`);
  await expect(page.getByTestId("reconstruction-state").first()).toContainText("Analysing photos");

  await page.getByTestId("cancel-reconstruction").click();
  await expect(page.getByTestId("reconstruction-state").first()).toContainText("Cancelled");
  await expect(page.getByText("Cancelled. Your photos are kept and the previous model is unchanged.").first()).toBeVisible();

  await page.getByTestId("retry-reconstruction").click();
  await expect(page.getByTestId("reconstruction-state").first()).toContainText("Reconstructing");
});
