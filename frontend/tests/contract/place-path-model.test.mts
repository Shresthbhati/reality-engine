/**
 * PL05 "Where am I": all known, one uncertain, one missing, none.
 *
 * Run with: npm run test:contract
 */
import { test } from "node:test";
import assert from "node:assert/strict";

import { adminPath, physicalPath } from "../../src/lib/places/place-path-model.ts";

const source = { id: "gb", name: "geoBoundaries", url: "", licence: "ODbL", attribution: "© geoBoundaries", year: 2021, retrieved_at: "" };
const place = (name: string, level_name: string) => ({ id: name, name, level_name, source });
const inside = (level: number, level_name: string, name: string) =>
  ({ level, level_name, status: "inside" as const, place: place(name, level_name), candidates: [], reason: "inside" });

test("all known: smallest first, each level names its source, licence and year", () => {
  const rows = adminPath([inside(2, "District", "D"), inside(1, "State", "S"), inside(0, "Country", "C")]);
  assert.deepEqual(rows.map((r) => r.text), ["D", "S", "C"]);
  assert.equal(rows[0]!.cards[0]!.source, "geoBoundaries, 2021, ODbL");
});

test("one uncertain level stays uncertain, with the reason", () => {
  const [row] = adminPath([
    { level: 2, level_name: "District", status: "uncertain", place: null, candidates: [place("A", "District"), place("B", "District")], reason: "near a border" },
  ]);
  assert.equal(row!.text, "District: A or B?");
  assert.equal(row!.reason, "near a border");
});

test("a missing level is left out, not guessed", () => {
  const rows = adminPath([
    { level: 2, level_name: null, status: "none", place: null, candidates: [], reason: "outside" },
    inside(1, "State", "S"),
  ]);
  assert.deepEqual(rows.map((r) => r.text), ["S"]);
});

test("none: no matches, no selection, or a selection in no room gives nothing", () => {
  assert.deepEqual(adminPath([]), []);
  const entities = { b: { id: "b", type: "building", name: "B" }, w: { id: "w", type: "wall", parent_id: "b" } };
  assert.deepEqual(physicalPath(entities, null), []);
  assert.deepEqual(physicalPath(entities, "w"), []);
});

test("Room, Storey, Building come from parent_id and contains, and only the levels the world has", () => {
  const entities = {
    b: { id: "b", type: "building", name: "Block", relationships: [{ type: "contains", target_id: "r" }] },
    r: { id: "r", type: "room", name: "Kitchen" },
    c: { id: "c", type: "object", name: "Chair", parent_id: "r" },
  };
  assert.deepEqual(physicalPath(entities, "c").map((l) => l.text), ["Kitchen", "Block"]);
});

test("the backend writes a relationship as `kind`, and that holds a level too", () => {
  const entities = {
    s: { id: "s", type: "storey", name: "Ground", relationships: [{ kind: "contains", target_id: "r" }] },
    r: { id: "r", type: "room", name: "Kitchen" },
  };
  assert.deepEqual(physicalPath(entities, "r").map((l) => l.text), ["Kitchen", "Ground"]);
});
