/** Workspace panels must paint above the viewport's floating toolbar, or it covers their tabs (QA03 / UI03). */
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const read = (p: string) => readFileSync(new URL(`../../src/components/${p}`, import.meta.url), "utf8");
const z = (s: string | undefined) => Number(/\bz-(\d+)\b/.exec(s ?? "")?.[1]);

test("export, evidence and query panels stack above the Add Pin / Markups toolbar", () => {
  const toolbar = z(/className="([^"]*)">\s*<CollabPresenceBar/.exec(read("viewport/World3DViewport.tsx"))?.[1]);
  assert.ok(toolbar > 0, "toolbar wrapper not found");
  for (const name of ["ExportPanel", "EvidenceRunPanel", "QueryPanel"]) {
    const panel = z(/className="(absolute top-4 [^"]*)"/.exec(read(`workspace/${name}.tsx`))?.[1]);
    assert.ok(panel > toolbar, `${name} z-${panel} is not above the toolbar's z-${toolbar}`);
  }
});
