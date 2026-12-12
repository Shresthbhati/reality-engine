import path from "node:path";
import { execFileSync } from "node:child_process";
import { test, expect } from "@playwright/test";
import { API_URL, watchErrors } from "./support";

const root = path.resolve(__dirname, "..", "..");
const sandbox = path.join(__dirname, "..", "test-results", "e2e");

function seedReconstructedShell(worldId: string) {
  execFileSync("python", [path.join(__dirname, "seed_shell.py"), worldId, "6", "5"], {
    cwd: root,
    env: {
      ...process.env,
      PYTHONPATH: root,
      DATABASE_URL: `sqlite+aiosqlite:///${path.join(sandbox, "app.db").replace(/\\/g, "/")}`,
      STORAGE_ROOT: path.join(sandbox, "storage"),
      WORLDSTORE_ROOT: path.join(sandbox, "worldstore"),
    },
    stdio: "pipe",
  });
}

test("Studio journey: inspect versioned provenance, consecutive corrections, diff, and versioned export with stale-artifact notice", async ({
  page,
  request,
}) => {
  test.setTimeout(90_000);
  const bag = watchErrors(page);

  // 1. Create world & seed V1 reconstructed shell
  const createRes = await request.post(`${API_URL}/api/worlds`, {
    data: { name: `Studio Journey ${Date.now()}` },
  });
  expect(createRes.status()).toBe(201);
  const { id: worldId } = (await createRes.json()) as { id: string };
  seedReconstructedShell(worldId);

  const worldMeta = (await (await request.get(`${API_URL}/api/worlds/${worldId}`)).json()) as {
    current_version_id: string;
  };
  const v1 = worldMeta.current_version_id;
  expect(v1).toBeTruthy();

  // 2. Open Studio & inspect wall-n with version-specific provenance
  const provenanceUrls: string[] = [];
  page.on("request", (req) => {
    if (req.url().includes(`/api/worlds/${worldId}/entities/wall-n/provenance`)) {
      provenanceUrls.push(req.url());
    }
  });

  await page.goto(`/worlds/${worldId}`);
  await expect(page.getByTestId("version-V1")).toBeVisible();

  // Expand Walls group in the Scene tree and select wall-n
  await page.getByRole("button", { name: /^Expand Walls/ }).click();
  await page.getByText("wall-n", { exact: true }).first().click();
  await expect(page.getByRole("heading", { name: "Wall" })).toBeVisible();

  // Check Evidence tab and verify ?version=v1 was requested
  await page.getByRole("tab", { name: "Evidence" }).click();
  await expect(page.getByTestId("entity-evidence-gallery")).toBeVisible();
  await expect.poll(() => provenanceUrls.some((u) => u.includes(`version=${encodeURIComponent(v1)}`))).toBe(true);

  // 3. Make two consecutive corrections without hitting a stale-parent 409
  await page.getByRole("button", { name: "Correct this item" }).click();
  await page.getByPlaceholder("e.g. office, meeting_room, primary_corridor").fill("North exterior wall");
  const [commit1Res] = await Promise.all([
    page.waitForResponse((r) => r.url().includes(`/api/worlds/${worldId}/commit`) && r.request().method() === "POST"),
    page.getByRole("button", { name: "Save correction" }).click(),
  ]);
  expect(commit1Res.status()).toBe(200);
  const commit1Body = (await commit1Res.json()) as { version_id: string };
  const v2 = commit1Body.version_id;
  expect(v2).not.toBe(v1);
  await expect(page.getByText("Correction saved")).toBeVisible();

  // Immediately make a second correction (exercises pendingVersionHead before status polling settles)
  await page.getByRole("button", { name: "Correct this item" }).click();
  await page.getByPlaceholder("e.g. office, meeting_room, primary_corridor").fill("North exterior wall verified");
  const [commit2Res] = await Promise.all([
    page.waitForResponse((r) => r.url().includes(`/api/worlds/${worldId}/commit`) && r.request().method() === "POST"),
    page.getByRole("button", { name: "Save correction" }).click(),
  ]);
  expect(commit2Res.status()).toBe(200);
  const commit2Body = (await commit2Res.json()) as { version_id: string };
  const v3 = commit2Body.version_id;
  expect(v3).not.toBe(v2);
  await expect(page.getByText("Correction saved")).toBeVisible();

  // 4. Compare versions via VersionDiffModal
  await page.getByRole("button", { name: "See what changed" }).click();
  await expect(page.getByRole("heading", { name: "WorldStore Version Comparison" })).toBeVisible();
  await expect(page.getByText("Modified Entities")).toBeVisible();
  await expect(page.getByText("wall-n").first()).toBeVisible();
  await page.getByRole("button", { name: "Close", exact: true }).click();

  // 5. Switch to historical V1, verify ?version=v1 provenance & versioned export + stale-artifact warning
  provenanceUrls.length = 0;
  await page.getByTestId("version-V1").click();
  await expect(page.getByTestId("return-current-version")).toBeVisible();
  await expect.poll(() => provenanceUrls.some((u) => u.includes(`version=${encodeURIComponent(v1)}`))).toBe(true);

  // Open ExportPanel via the Studio event (same trigger as ActionsMenu -> Export)
  await page.evaluate(() => window.dispatchEvent(new Event("open-export-panel")));
  const exportDialog = page.getByRole("dialog", { name: "Universal Exporter" });
  await expect(exportDialog).toBeVisible();
  await expect(exportDialog.getByTestId("export-target-version")).toContainText(`Historical ${v1.slice(0, 8)}`);

  const glbExportBtn = exportDialog.getByRole("button", { name: /Export GLB Binary/i });
  await expect(glbExportBtn).toBeEnabled();
  const [exportRes] = await Promise.all([
    page.waitForResponse((r) => r.url().includes(`/api/worlds/${worldId}/export`) && r.request().method() === "POST"),
    glbExportBtn.click(),
  ]);
  expect(exportRes.status()).toBe(200);
  const exportReqBody = exportRes.request().postDataJSON() as { format: string; version: string | null };
  expect(exportReqBody).toEqual({ format: "glb", version: v1 });
  await expect(exportDialog).toContainText(`from version ${v1.slice(0, 8)}`);

  // Reopen ExportPanel: derived-artifacts now has 1 stale export from V1 (< HEAD V3)
  await exportDialog.getByRole("button", { name: "Close export dialog" }).click();
  await page.evaluate(() => window.dispatchEvent(new Event("open-export-panel")));
  await expect(exportDialog.getByTestId("stale-exports-notice")).toContainText("1 previous export was built from an older version than HEAD");

  expect(bag.errors, bag.errors.join("\n")).toEqual([]);
});
