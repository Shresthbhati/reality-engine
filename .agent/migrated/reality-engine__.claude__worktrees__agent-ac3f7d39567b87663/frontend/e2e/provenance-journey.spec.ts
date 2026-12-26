import path from "node:path";
import { execFileSync } from "node:child_process";
import { test, expect, type APIRequestContext } from "@playwright/test";
import { API_URL, watchErrors } from "./support";

const root = path.resolve(__dirname, "..", "..");
const sandbox = path.join(__dirname, "..", "test-results", "e2e");

/** Minimal valid JPEG bytes (SOI + APP0 + EOI) accepted by POST /api/uploads. */
const MINIMAL_JPEG = Buffer.from([
  0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, 0x4a, 0x46, 0x49, 0x46, 0x00, 0x01,
  0x01, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00, 0xff, 0xd9,
]);

async function createWorld(request: APIRequestContext, prefix: string): Promise<string> {
  const res = await request.post(`${API_URL}/api/worlds`, { data: { name: `${prefix} ${Date.now()}` } });
  expect(res.status(), await res.text()).toBe(201);
  return ((await res.json()) as { id: string }).id;
}

function seedShell(worldId: string, sessionId?: string) {
  const args = [path.join(__dirname, "seed_shell.py"), worldId, "6", "5"];
  if (sessionId) args.push(sessionId);
  execFileSync("python", args, {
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

test.describe("generated-world provenance, versions, and real UI states (real API)", () => {
  test("provenance survives generated builds, completion & edits; version switching & diff modal work", async ({
    page,
    request,
  }) => {
    test.setTimeout(120_000);
    const bag = watchErrors(page);

    // 1. Real world + real capture session + real uploaded JPEG + seeded RECONSTRUCTED shell linked to that session.
    const worldId = await createWorld(request, "Provenance Journey");
    const sessRes = await request.post(`${API_URL}/api/sessions`, {
      data: { name: "Facade Capture", world_id: worldId },
    });
    expect(sessRes.status(), await sessRes.text()).toBe(201);
    const sessionId = ((await sessRes.json()) as { id: string }).id;

    const upRes = await request.post(`${API_URL}/api/uploads?session_id=${encodeURIComponent(sessionId)}`, {
      multipart: {
        file: { name: "facade-test.jpg", mimeType: "image/jpeg", buffer: MINIMAL_JPEG },
      },
    });
    expect(upRes.ok(), await upRes.text()).toBeTruthy();
    const { evidence_id: evidenceId } = (await upRes.json()) as { evidence_id: string };

    seedShell(worldId, sessionId);

    // 2. Open studio: V1 active, reconstructed 'wall-n' traces to session + uploaded photo.
    await page.goto(`/worlds/${worldId}`);
    await expect(page.locator("canvas").first()).toBeVisible();
    await expect(page.getByTestId("version-V1")).toBeVisible();
    await expect(page.getByTestId("version-V1")).toHaveAttribute("aria-pressed", "true");
    // ReconstructionStatusBar must never claim "No model yet" or "0/0 photos placed" when a version exists.
    await expect(page.getByTestId("model-state")).not.toContainText("No model yet");
    await expect(page.getByTestId("model-state")).not.toContainText("0/0 photos placed");

    // Hierarchy row is keyboard-operable (<button>) and exposes aria-pressed.
    const wallBtn = page.getByRole("button", { name: "wall-n", exact: true });
    await expect(async () => {
      await wallBtn.focus();
      await page.keyboard.press("Enter");
      await expect(page.getByText("Provenance Pipeline")).toBeVisible({ timeout: 2000 });
    }).toPass({ timeout: 15_000 });
    await expect(wallBtn).toHaveAttribute("aria-pressed", "true");
    // Default 'All' tab shows Provenance Pipeline, Source Evidence, and Provenance & Lineage.
    await expect(page.getByText("RECONSTRUCTED", { exact: true }).first()).toBeVisible();
    await expect(page.getByText(sessionId).first()).toBeVisible();
    await expect(page.getByText("facade-test.jpg").first()).toBeVisible();
    await expect(page.getByRole("link", { name: "Open Evidence" })).toHaveAttribute("href", `/evidence/${evidenceId}`);
    await expect(page.getByRole("button", { name: "View Photo" })).toBeVisible();
    // Provenance tab also shows Derivation, Source Session, and WorldStore Version.
    await page.getByRole("button", { name: "Provenance", exact: true }).click();
    await expect(page.getByText("Provenance & Lineage")).toBeVisible();
    await page.getByRole("button", { name: "Overview", exact: true }).click();

    // 3. Build a GENERATED room ('Study') via UI -> V2.
    await page.getByTestId("open-build").click();
    const buildDialog = page.getByRole("dialog", { name: "Build" });
    await buildDialog.getByRole("tab", { name: "room" }).click();
    await buildDialog.locator("input").first().fill("Study");
    await buildDialog.getByLabel("Width (m)").fill("4");
    await buildDialog.getByRole("button", { name: "Build room" }).click();
    await expect(buildDialog).toBeHidden();
    await expect(page.getByTestId("version-V2")).toHaveAttribute("aria-pressed", "true");

    // 4. Propose & Accept interior completion via UI -> V3.
    await page.getByTestId("open-complete").click();
    const completeDialog = page.getByRole("dialog", { name: "Complete interior" });
    await completeDialog.getByLabel("Interior name").fill("pflat");
    await completeDialog.getByRole("button", { name: "Propose", exact: true }).click();
    await expect(completeDialog.getByTestId("complete-proposal").first()).toBeVisible({ timeout: 60_000 });
    await expect(completeDialog.getByTestId("complete-diff-existing")).toHaveText("7 GENERATED, 2 RECONSTRUCTED");
    await expect(completeDialog.getByTestId("complete-diff-added")).toHaveText(/^\d+ GENERATED \(PROPOSED\)$/);
    await completeDialog.getByRole("button", { name: "Accept as GENERATED" }).click();
    await expect(completeDialog.getByTestId("complete-notice")).toContainText("Accepted:");
    await completeDialog.getByRole("button", { name: "Close" }).first().click();
    await expect(page.getByTestId("version-V3")).toHaveAttribute("aria-pressed", "true");

    // 5. Scoped edit of 'Study' in Generated panel -> V4.
    await page.getByTestId("open-generated").click();
    const genDialog = page.getByRole("dialog", { name: "Generated" });
    await genDialog.getByTestId("generated-list").getByRole("button", { name: /Study/ }).click();
    const editForm = genDialog.getByTestId("generated-edit");
    await editForm.getByLabel("Width (m)").fill("6");
    await editForm.getByRole("button", { name: "Save changes" }).click();
    await expect(genDialog.getByTestId("generated-result")).toHaveText(/\d+ changed - \d+ unchanged - \d+ removed/);
    await genDialog.getByRole("button", { name: "Close" }).click();
    await expect(page.getByTestId("version-V4")).toHaveAttribute("aria-pressed", "true");

    // 6. Provenance visibility after generated builds & edits:
    // Generated 'Study-floor' MUST show GENERATED (not "Inferred (GENERATED)"), Unassigned session, and NO source photographs.
    await page.getByRole("button", { name: "Query", exact: true }).nth(1).click();
    await expect(async () => {
      await page.getByRole("button", { name: /Study-floor/ }).click();
      await expect(page.getByRole("complementary").getByText("Study-floor", { exact: true }).first()).toBeVisible({ timeout: 2000 });
    }).toPass({ timeout: 15_000 });
    await expect(page.getByText("GENERATED", { exact: true }).first()).toBeVisible();
    await expect(page.getByText("Generated", { exact: true }).nth(1)).toBeVisible();
    await expect(page.getByText(/Inferred \(GENERATED\)/)).toHaveCount(0);
    await expect(page.getByText("Unassigned", { exact: true }).first()).toBeVisible();
    await expect(page.getByText(/This version has no source capture sessions \(procedurally generated/i)).toBeVisible();
    await expect(page.getByText("facade-test.jpg")).toHaveCount(0);

    // Reconstructed 'wall-n' MUST still trace to the capture session & photo.
    await page.getByRole("button", { name: "Hierarchy", exact: true }).click();
    await expect(async () => {
      await page.getByRole("button", { name: "wall-n", exact: true }).click();
      await expect(page.getByText("RECONSTRUCTED", { exact: true }).first()).toBeVisible({ timeout: 2000 });
    }).toPass({ timeout: 15_000 });
    await expect(page.getByText(sessionId).first()).toBeVisible();
    await expect(page.getByText("facade-test.jpg").first()).toBeVisible();

    // 7. Version switching in ReconstructionStatusBar: V1 (before Study) -> V4 (HEAD).
    await page.getByRole("button", { name: "Query", exact: true }).nth(1).click();
    await expect(page.getByText("Study-floor", { exact: true }).first()).toBeVisible();

    await page.getByTestId("version-V1").click();
    await expect(page.getByText("Viewing V1, an earlier version")).toBeVisible();
    await expect(page.getByText("Study-floor", { exact: true })).toHaveCount(0);

    await page.getByTestId("version-V4").click();
    await expect(page.getByText("Viewing V1, an earlier version")).toHaveCount(0);
    await expect(page.getByText("Study-floor", { exact: true }).first()).toBeVisible();

    // 8. Versions tab & VersionDiffModal (real /diff API), accessible dialog + Escape-to-close.
    await page.getByRole("button", { name: /Versions/ }).click();
    await expect(page.getByText("HEAD", { exact: true }).first()).toBeVisible();
    await page.getByRole("button", { name: "Compare HEAD vs Parent" }).click();
    const diffDialog = page.getByRole("dialog", { name: "WorldStore Version Comparison" });
    await expect(diffDialog).toBeVisible();
    await expect(diffDialog.getByText("Modified Entities")).toBeVisible();
    await expect(diffDialog.getByText("Geometry Changes")).toBeVisible();
    await expect(diffDialog.getByText(/Entity Changes \(\d+\)/)).toBeVisible();
    await page.keyboard.press("Escape");
    await expect(diffDialog).toHaveCount(0);

    // 9. Real API error state: duplicate room name returns 409 verbatim in BuildModal; Escape closes BuildModal.
    // No post-accept 409 on /completion/proposals/*/diff should occur.
    expect(bag.errors, bag.errors.join("\n")).toEqual([]);
    await page.getByTestId("open-build").click();
    const dupDialog = page.getByRole("dialog", { name: "Build" });
    await dupDialog.getByRole("tab", { name: "room" }).click();
    await dupDialog.locator("input").first().fill("Study");
    await dupDialog.getByRole("button", { name: "Build room" }).click();
    await expect(dupDialog.getByRole("alert")).toContainText("Study");
    await page.keyboard.press("Escape");
    await expect(dupDialog).toHaveCount(0);

    const unexpected = bag.errors.filter((e) => !/HTTP 409 POST .*\/rooms$/.test(e));
    expect(unexpected, unexpected.join("\n")).toEqual([]);
  });

  test("empty states and keyboard-accessible interactions on a fresh world (real API)", async ({
    page,
    request,
  }) => {
    test.setTimeout(60_000);
    const bag = watchErrors(page);
    const worldId = await createWorld(request, "Empty & Keyboard");

    await page.goto(`/worlds/${worldId}`);
    await expect(page.locator("canvas").first()).toBeVisible();

    // Empty state: Generated dialog + Escape-to-close
    await page.getByTestId("open-generated").click();
    const genDialog = page.getByRole("dialog", { name: "Generated" });
    await expect(genDialog.getByTestId("generated-empty")).toBeVisible();
    await page.keyboard.press("Escape");
    await expect(genDialog).toHaveCount(0);

    // Empty state: Versions tab
    await page.getByRole("button", { name: /Versions/ }).click();
    await expect(page.getByText("No version snapshots recorded yet")).toBeVisible();

    // Keyboard: [, ] toggle left nav, right inspector (empty world has no-geometry-explanation over canvas)
    // Toggling nav unmounts/remounts WorldNavPanel back to its default Hierarchy tab ("No spatial entities registered").
    await page.getByTestId("no-geometry-explanation").click();
    await page.keyboard.press("[");
    await expect(page.getByText("No version snapshots recorded yet")).toBeHidden();
    await page.keyboard.press("[");
    await expect(page.getByText("No spatial entities registered")).toBeVisible();

    await page.keyboard.press("]");
    await expect(page.getByRole("button", { name: "Expand Inspector [ ] ]" })).toBeVisible();
    await page.keyboard.press("]");
    await expect(page.getByRole("button", { name: "Collapse Inspector [ ] ]" })).toBeVisible();

    // Keyboard: Ctrl+K opens Command Palette, Escape closes it
    await page.keyboard.press("Control+k");
    const cmdInput = page.getByPlaceholder("Search Reality Engine…");
    await expect(cmdInput).toBeVisible();
    await page.keyboard.press("Escape");
    await expect(cmdInput).toHaveCount(0);

    // Keyboard: Focus open-build -> Enter opens BuildModal -> switch tab with Enter
    const buildBtn = page.getByTestId("open-build");
    await buildBtn.focus();
    await page.keyboard.press("Enter");
    const buildDialog = page.getByRole("dialog", { name: "Build" });
    await expect(buildDialog).toBeVisible();
    const buildingTab = buildDialog.getByRole("tab", { name: "building" });
    await buildingTab.focus();
    await page.keyboard.press("Enter");
    await expect(buildDialog.getByLabel("Building name")).toBeVisible();
    await buildDialog.getByRole("button", { name: "Close" }).click();

    // An empty world with no committed version yet legitimately returns 404 for /worldir and /cameras.
    const unexpected = bag.errors.filter((e) => !/HTTP 404 GET .*\/(worldir|cameras)$/.test(e));
    expect(unexpected, unexpected.join("\n")).toEqual([]);
  });
});

test.describe("mocked loading & error states (network-intercepted)", () => {
  test("[MOCKED] GeneratedPanel loading spinner, 500 error alert, and Retry recovery", async ({
    page,
    request,
  }) => {
    const worldId = await createWorld(request, "Mocked Gen");
    await page.goto(`/worlds/${worldId}`);
    await expect(page.locator("canvas").first()).toBeVisible();

    let attempt = 0;
    await page.route(`**/api/worlds/${worldId}/generated`, async (route) => {
      attempt += 1;
      if (attempt === 1) {
        await new Promise((r) => setTimeout(r, 400));
        await route.fulfill({
          status: 500,
          contentType: "application/json",
          body: JSON.stringify({ detail: "Simulated generated-list outage" }),
        });
      } else {
        await route.fulfill({ status: 200, contentType: "application/json", body: "[]" });
      }
    });

    await page.getByTestId("open-generated").click();
    const dialog = page.getByRole("dialog", { name: "Generated" });
    await expect(dialog.getByText("Loading…")).toBeVisible();
    await expect(dialog.getByRole("alert")).toContainText("Simulated generated-list outage");
    await dialog.getByRole("button", { name: "Retry" }).click();
    await expect(dialog.getByTestId("generated-empty")).toBeVisible();
  });

  test("[MOCKED] VersionDiffModal loading spinner and 500 error state", async ({ page, request }) => {
    const worldId = await createWorld(request, "Mocked Diff");
    seedShell(worldId);
    // Create a second version so Compare HEAD vs Parent is enabled.
    const r2 = await request.post(`${API_URL}/api/worlds/${worldId}/rooms`, {
      data: { name: "MockRoom", width: 4, depth: 3, height: 2.6 },
    });
    expect(r2.status()).toBe(201);

    await page.goto(`/worlds/${worldId}`);
    await expect(page.locator("canvas").first()).toBeVisible();
    await expect(page.getByTestId("version-V1")).toBeVisible();

    await page.route(`**/api/worlds/${worldId}/diff*`, async (route) => {
      await new Promise((r) => setTimeout(r, 400));
      await route.fulfill({
        status: 500,
        contentType: "application/json",
        body: JSON.stringify({ detail: "Simulated diff engine failure" }),
      });
    });

    await page.getByRole("button", { name: /Versions/ }).click();
    await page.getByRole("button", { name: "Compare HEAD vs Parent" }).click();
    await expect(page.getByText("Computing WorldStore geometric & semantic delta...")).toBeVisible();
    await expect(page.getByText("No Version Comparison Available")).toBeVisible();
    await expect(page.getByText("Simulated diff engine failure")).toBeVisible();
  });

  test("[MOCKED] AdaptiveInspector provenance tracing loading state", async ({ page, request }) => {
    const worldId = await createWorld(request, "Mocked Prov");
    seedShell(worldId);

    await page.goto(`/worlds/${worldId}`);
    await expect(page.locator("canvas").first()).toBeVisible();
    await expect(page.getByTestId("version-V1")).toBeVisible();

    let release!: () => void;
    const gate = new Promise<void>((r) => {
      release = r;
    });
    await page.route(`**/api/worlds/${worldId}/entities/*/provenance`, async (route) => {
      await gate;
      await route.continue();
    });

    await expect(async () => {
      await page.getByRole("button", { name: "wall-n", exact: true }).click();
      await expect(page.getByText("Provenance Pipeline")).toBeVisible({ timeout: 2000 });
    }).toPass({ timeout: 15_000 });
    await expect(page.getByText("Tracing evidence…")).toBeVisible();
    release();
    await expect(page.getByText("Tracing evidence…")).toHaveCount(0);
  });
});
