import { test, expect } from "@playwright/test";
import { seed } from "./support";

test("an old report link says reports are not served and invents none", async ({ page }) => {
  await page.goto("/reports/x");
  await expect(page.getByText("The API does not list or serve reports.")).toBeVisible();
  await expect(page.getByRole("cell", { name: "Report", exact: true })).toHaveCount(0);
});

// #596 folded Evidence into Capture: next.config.ts redirects /evidence to Home, so its counter page is not served.
test("the retired /evidence route lands on Home", async ({ page }) => {
  await page.goto("/evidence");
  await expect(page).toHaveURL(/\/$/);
});

test("unreachable API shows an error state, not an empty state (/worlds and Home)", async ({ page }) => {
  await page.route("**/api/**", (r) => r.abort("connectionrefused"));

  await page.goto("/worlds");
  await expect(page.getByRole("alert").first()).toBeVisible();
  await expect(page.getByText(/No worlds yet/i)).toHaveCount(0);

  await page.goto("/");
  await expect(page.getByRole("region", { name: "Recent Worlds" }).getByRole("alert")).toBeVisible();
  await expect(page.getByText(/No worlds yet/i)).toHaveCount(0);
  await expect(page.locator("footer").getByRole("status")).toHaveText("Offline");
});

test("HTTP 500 on Home worlds shows role=alert with Retry and recovers when API returns 200", async ({ page }) => {
  let fail = true;
  await page.route("**/api/worlds*", (route) => {
    if (fail) {
      return route.fulfill({
        status: 500,
        contentType: "application/json",
        body: JSON.stringify({ detail: "Injected server error" }),
      });
    }
    return route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        items: [
          {
            id: "w-ui07",
            name: "Recovered World",
            description: null,
            status: "active",
            latitude: null,
            longitude: null,
            session_count: 1,
            current_version_id: null,
            thumbnail_url: null,
            created_at: "2026-12-23T12:00:00Z",
          },
        ],
        total: 1,
      }),
    });
  });

  await page.goto("/");
  const recent = page.getByRole("region", { name: "Recent Worlds" });
  const alert = recent.getByRole("alert");
  await expect(alert).toBeVisible();
  await expect(alert).toContainText(/Couldn't load worlds\./);
  await expect(recent.getByText(/No worlds yet/i)).toHaveCount(0);

  const retryButton = alert.getByRole("button", { name: "Retry" });
  await expect(retryButton).toBeVisible();

  fail = false;
  await retryButton.click();
  await expect(recent.getByText("Recovered World")).toBeVisible();
  await expect(recent.getByRole("alert")).toHaveCount(0);
});

test("studio: a world that fails to load is an error with Retry, not an empty world", async ({ page }) => {
  await page.route("**/api/worlds/*/worldir*", (route) => route.fulfill({ status: 500, body: "{}" }));
  await page.goto(`/worlds/${seed().worldId}`);
  await expect(page.getByRole("button", { name: "Retry" }).first()).toBeVisible({ timeout: 60000 });
  await expect(page.getByText("No 3D Reconstructed World Available")).toHaveCount(0);
});
