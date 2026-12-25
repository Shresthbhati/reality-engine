/** PL07: the five layouts. The seeded world has no position, so the map layouts must offer "Place on map". */
import { test, expect } from "@playwright/test";
import { seed, visit } from "./support";

test("layouts mount only their panes, and an unplaced world has no map", async ({ page }) => {
  const bag = await visit(page, `/worlds/${seed().worldId}`);
  const view = page.getByRole("group", { name: "View" });
  const panes = async (label: string) => {
    await view.getByRole("button", { name: label, exact: true }).click();
    return Promise.all(["pane-3d", "pane-plan", "pane-map"].map((id) => page.getByTestId(id).count()));
  };
  expect(await panes("3D Studio")).toEqual([1, 0, 0]);
  expect(await panes("2D Plan")).toEqual([0, 1, 0]);
  expect(await panes("Plan + 3D")).toEqual([1, 1, 0]);
  expect(await panes("Map + 3D")).toEqual([1, 0, 0]);
  await expect(page.getByTestId("split-view").getByRole("button", { name: "Place on map" })).toBeVisible();
  expect(await panes("Map")).toEqual([0, 0, 0]);
  expect(bag.errors).toEqual([]);
});
