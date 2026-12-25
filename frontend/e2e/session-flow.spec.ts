import fs from "node:fs";
import path from "node:path";
import { test, expect } from "@playwright/test";
import { API_URL, seed } from "./support";

/**
 * U.5: one guided flow for starting a session, with processing states that match the backend's real stages.
 * Only the status RESPONSE is stubbed (to hold a job in each stage); stage names are read from apps/api/jobs.py, so a new
 * backend stage without a label fails tests/contract/stage-labels.test.mts and a UI that invents progress fails here.
 */
const jobsPy = fs.readFileSync(path.resolve(__dirname, "../../apps/api/jobs.py"), "utf8");
const BACKEND_STAGES = [...new Set([...jobsPy.matchAll(/(?:job\.stage\s*=\s*"([a-z_]+)"|aw_commit_job_fields\(\s*stage="([a-z_]+)")/g)].map((m) => m[1] || m[2]))];

test("the backend stage list was found", () => {
  expect(BACKEND_STAGES.length).toBeGreaterThanOrEqual(5);
});

test("/sessions/new is not a form any more: it lands on the guided flow", async ({ page }) => {
  await page.goto("/sessions/new");
  await expect(page).toHaveURL(/\/capture$/);
  await expect(page.getByRole("heading", { name: "Capture & Guidance" })).toBeVisible();
  await expect(page.getByLabel("Name")).toHaveCount(0); // no up-front configuration form
});

test("/sessions/new keeps ?world= so adding to an existing world still works", async ({ page }) => {
  const { worldId } = seed();
  await page.goto(`/sessions/new?world=${worldId}`);
  await expect(page).toHaveURL(new RegExp(`/capture\\?world=${worldId}$`));
});

test("Home's New session opens capture at Add photos with nothing running", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("link", { name: "New session" }).first().click();
  await expect(page).toHaveURL(/\/capture$/);
  const steps = page.getByRole("list", { name: "Capture steps" });
  await expect(steps.locator("[aria-current=step]")).toHaveText("2. Add photos");
  await expect(page.getByTestId("running-job")).toHaveCount(0); // nothing pretends to have started
  await expect(page.getByRole("progressbar")).toHaveCount(0);
});

const LABEL: Record<string, string> = {
  verifying_artifact: "Checking the uploaded files",
  registering: "Registering the world",
  checking_reconstruction_backend: "Checking the reconstruction engine",
  resolving_evidence: "Collecting your photos",
  analyzing_evidence: "Analysing the photos",
  committing_version: "Saving the new version",
};

for (const stage of BACKEND_STAGES) {
  test(`stage "${stage}" shows its plain-language name, no percentage, no progress bar`, async ({ page, request }) => {
    const created = await request.post(`${API_URL}/api/sessions`, { data: { name: `Stage ${stage}` } });
    expect(created.ok()).toBeTruthy();
    const { id } = (await created.json()) as { id: string };
    await page.route("**/api/jobs", (route) =>
      route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({ items: [{ id: "job_stub", status: "running", stage, entity_type: "session", entity_id: id }] }),
      }),
    );
    await page.route("**/api/jobs/job_stub/**", (route) => route.fulfill({ status: 200, contentType: "application/json", body: '{"items":[],"stages":[]}' }));
    await page.goto("/capture");
    const step = page.getByTestId("running-job");
    const expected = LABEL[stage] ?? stage.replace(/_/g, " ").replace(/^./, (c) => c.toUpperCase());
    await expect(step).toContainText(expected);
    // the processing step itself carries no percentage (the static capture tip "overlap 60%" is advice, not progress)
    await expect(step).not.toContainText(/\d+\s*%/);
    await expect(page.getByRole("progressbar")).toHaveCount(0);
  });
}
