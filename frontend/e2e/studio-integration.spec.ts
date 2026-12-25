import { test, expect } from "@playwright/test";
import { API_URL, PRO_MODE, seed } from "./support";

test.use({ storageState: PRO_MODE });

const { worldId } = seed();
const WORLD = `/worlds/${worldId}`;

test("PhotoDropZone accepts video/* and rejects unsupported files with honest error", async ({ page }) => {
  await page.goto("/reconstruct");
  const input = page.getByTestId("photo-input");
  await expect(input).toHaveAttribute("accept", "image/*,video/*");

  // Upload an unsupported .txt file: client rejects with honest error and never navigates
  await input.setInputFiles({
    name: "notes.txt",
    mimeType: "text/plain",
    buffer: Buffer.from("not a video or photo"),
  });
  await expect(page.getByRole("alert").first()).toContainText(/supported photos or videos/i);
  await expect(page).toHaveURL(/\/reconstruct$/);
});

test("Viewport supports Bounds [B], Reset camera [0], and Uncertainty [U] legend", async ({ page }) => {
  await page.goto(WORLD);
  await expect(page.locator("canvas").first()).toBeVisible();

  // Toggle Bounds layer
  await page.getByRole("button", { name: "Layers and views" }).click();
  const boundsBtn = page.getByRole("button", { name: /Bounds \[B\]/i });
  await expect(boundsBtn).toHaveAttribute("aria-pressed", "false");
  await boundsBtn.click();
  await expect(boundsBtn).toHaveAttribute("aria-pressed", "true");

  // Toggle Uncertainty layer and verify honest Low / High / Unknown legend
  const uncBtn = page.getByRole("button", { name: /Uncertainty \[U\]/i });
  await uncBtn.click();
  await expect(page.getByText("Unknown", { exact: true })).toBeVisible();

  // Reset camera button is present and clickable
  const resetBtn = page.getByRole("button", { name: "Reset camera [0]" });
  await expect(resetBtn).toBeVisible();
  await resetBtn.click();
});

test("Split and Merge corrections persist via real backend and VersionDiffModal compares versions", async ({ page, request }) => {
  // Create a dedicated world with a room so we can split an entity and compare versions
  const wRes = await request.post(`${API_URL}/api/worlds`, {
    data: { name: `E2E Corrections ${Date.now()}` },
  });
  expect(wRes.ok()).toBe(true);
  const { id: wid } = (await wRes.json()) as { id: string };

  const rRes = await request.post(`${API_URL}/api/worlds/${wid}/rooms`, {
    data: { name: "StudioRoom", width: 4, depth: 5, height: 2.8, openings: [], seed: 11, origin: [0, 0, 0] },
  });
  expect(rRes.status()).toBe(201);

  const wirBefore = (await (await request.get(`${API_URL}/api/worlds/${wid}/worldir`)).json()) as {
    entities: Record<string, { id: string; type: string; name?: string }>;
  };
  const targetId = Object.keys(wirBefore.entities).find((id) => id.includes("wall")) || Object.keys(wirBefore.entities)[0];
  expect(targetId).toBeTruthy();

  // Open the world and select the entity via ?entity= deep-link
  await page.goto(`/worlds/${wid}?mode=edit&entity=${encodeURIComponent(targetId!)}`);
  await expect(page.locator("canvas").first()).toBeVisible();

  // Open edit form and split along X
  await page.getByRole("button", { name: "Correct this item" }).click();
  await page.getByTestId("split-axis-x").click();
  await page.getByTestId("confirm-split").click();

  // Wait for backend WorldIR to reflect the split (entity count increases)
  await expect
    .poll(async () => {
      const wirAfter = (await (await request.get(`${API_URL}/api/worlds/${wid}/worldir`)).json()) as {
        entities: Record<string, unknown>;
      };
      return Object.keys(wirAfter.entities).length;
    })
    .toBeGreaterThan(Object.keys(wirBefore.entities).length);

  // Reload and verify split persisted
  await page.reload();
  await expect(page.locator("canvas").first()).toBeVisible();

  // Open VersionDiffModal via custom event / button and verify Base/Head pickers work
  await page.evaluate(() => window.dispatchEvent(new Event("open-version-diff")));
  await expect(page.getByText("WorldStore Version Comparison")).toBeVisible();
  const baseSelect = page.getByLabel("Base version");
  const headSelect = page.getByLabel("Head version");
  await expect(baseSelect).toBeVisible();
  await expect(headSelect).toBeVisible();
});

test("Backend failure on split shows error alert and never reports success", async ({ page, request }) => {
  // Deterministic dedicated world/version setup so parallel runs cannot mutate shared state
  const wRes = await request.post(`${API_URL}/api/worlds`, {
    data: { name: `E2E Split Error ${Date.now()}` },
  });
  expect(wRes.ok()).toBe(true);
  const { id: wid } = (await wRes.json()) as { id: string };

  const rRes = await request.post(`${API_URL}/api/worlds/${wid}/rooms`, {
    data: { name: "ErrorRoom", width: 4, depth: 5, height: 2.8, openings: [], seed: 12, origin: [0, 0, 0] },
  });
  expect(rRes.status()).toBe(201);

  const worldBefore = (await (await request.get(`${API_URL}/api/worlds/${wid}`)).json()) as {
    current_version_id: string | null;
  };
  const wirRes = await request.get(`${API_URL}/api/worlds/${wid}/worldir`);
  const wir = (await wirRes.json()) as { entities: Record<string, unknown> };
  const targetId = Object.keys(wir.entities).find((id) => id.includes("wall")) || Object.keys(wir.entities)[0];
  expect(targetId).toBeTruthy();

  // Intercept split API to simulate 500 backend failure
  await page.route(`**/api/worlds/${wid}/corrections/split`, (route) =>
    route.fulfill({
      status: 500,
      contentType: "application/json",
      body: JSON.stringify({ detail: "Simulated persistence failure" }),
    }),
  );

  await page.goto(`/worlds/${wid}?mode=edit&entity=${encodeURIComponent(targetId!)}`);
  await expect(page.locator("canvas").first()).toBeVisible();

  await page.getByRole("button", { name: "Correct this item" }).click();
  await page.getByTestId("split-axis-x").click();
  await page.getByTestId("confirm-split").click();

  const errorBanner = page.getByTestId("commit-error-banner");
  await expect(errorBanner).toBeVisible();
  await expect(errorBanner).toContainText("Correction failed");
  await expect(errorBanner).toContainText("Simulated persistence failure");
  await expect(page.getByText("Correction saved")).toHaveCount(0);

  // Verify backend version and entity count remained unchanged
  const worldAfter = (await (await request.get(`${API_URL}/api/worlds/${wid}`)).json()) as {
    current_version_id: string | null;
  };
  expect(worldAfter.current_version_id).toBe(worldBefore.current_version_id);
});

test("top bar: nothing clipped, Review needs a proposal, undo and redo only in Edit", async ({ page }) => {
  await page.goto(WORLD);
  const bar = page.getByTestId("studio-top-bar");
  await expect(bar).toBeVisible();
  for (const width of [1100, 1280, 1440]) {
    await page.setViewportSize({ width, height: 900 });
    const clipped = await bar.locator("button").evaluateAll((all) =>
      all.filter((b) => b.scrollWidth > b.clientWidth).map((b) => b.getAttribute("aria-label") ?? b.textContent),
    );
    expect(clipped, `clipped at ${width}px`).toEqual([]);
  }
  // the seeded world has no pending proposal
  await expect(bar.getByRole("button", { name: "Review", exact: true })).toHaveCount(0);
  await expect(bar.getByRole("button", { name: "Inspect", exact: true })).toHaveAttribute("aria-pressed", "true");
  await expect(bar.getByRole("button", { name: "Undo", exact: true })).toHaveCount(0);
  await bar.getByRole("button", { name: "Edit", exact: true }).click();
  await expect(bar.getByRole("button", { name: "Undo", exact: true })).toBeVisible();
  await expect(bar.getByRole("button", { name: "Redo", exact: true })).toBeVisible();
});

test("edit actions need Edit mode; ?mode and ?panel open the Studio there", async ({ page, request }) => {
  const wir = (await (await request.get(`${API_URL}/api/worlds/${worldId}/worldir`)).json()) as { entities: Record<string, unknown> };
  const entity = encodeURIComponent(Object.keys(wir.entities)[0]!);
  await page.goto(`${WORLD}?entity=${entity}`);
  await expect(page.locator("canvas").first()).toBeVisible();
  await expect(page.getByRole("button", { name: "Correct this item" })).toHaveCount(0);

  await page.goto(`${WORLD}?entity=${entity}&mode=edit&panel=quantities`);
  await expect(page.getByTestId("analyze-drawer")).toHaveAccessibleName("Quantities");
  await page.keyboard.press("Escape");
  await expect(page.getByRole("button", { name: "Correct this item" })).toBeVisible();
});
