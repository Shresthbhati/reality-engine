/**
 * Place path model (PL05): two breadcrumb rows — physical (world) and
 * administrative (City › District › State › Country). Covers: all known,
 * one uncertain, one missing, none.
 */
import { test } from "node:test";
import assert from "node:assert/strict";
import { placePathModel, type PathNode } from "../../src/lib/places/place-path-model.ts";
import type { GetWorldPlaceResponse } from "../../src/lib/api/places.ts";

const source = { id: "s-1", name: "geoBoundaries", url: null, licence: "ODbL", attribution: "geoBoundaries", year: 2021, retrieved_at: null };

const place = (id: string, name: string, level: string, levelName: string | null = null, sourceId: string | null = "s-1") =>
  ({ id, name, system: "admin", level, level_name: levelName, country: "X", valid_from: null, valid_to: null, source: sourceId ? source : null });

const match = ({ place, candidates = [], level_name = null, reason = null }:
  { place: { id: string; name: string; level: string; level_name: string | null; source: typeof source | null } | null; candidates?: typeof place[]; level_name: string | null; reason: string | null }) =>
  ({ place, candidates, level_name, reason });

const response = (overrides: Partial<GetWorldPlaceResponse>): GetWorldPlaceResponse => ({
  world_id: "w-1",
  position: { lat: 28.6, lon: 77.2, accuracy_m: 5, from: "world", site_id: null },
  physical: [{ kind: "world" as const, id: "w-1", name: "My Home" }],
  administrative: [],
  sources: [source],
  reason: null,
  ...overrides,
});

test("all known: City › District › State › Country", () => {
  const out = placePathModel(response({
    administrative: [
      match({ place: place("c1", "Country", "country", "Country"), level_name: "Country" }),
      match({ place: place("c2", "State", "state", "State"), level_name: "State" }),
      match({ place: place("c3", "District", "district", "District"), level_name: "District" }),
      match({ place: place("c4", "City", "city", "City"), level_name: "City" }),
    ],
  }));
  assert.deepStrictEqual(out.administrativeRow.map((n) => n.label), ["City", "District", "State", "Country"]);
  assert.deepStrictEqual(out.administrativeRow.map((n) => n.certain), [true, true, true, true]);
  assert.deepStrictEqual(out.administrativeRow[0].source, source);
  assert.deepStrictEqual(out.physicalRow.map((n) => n.label), ["My Home"]);
  assert.strictEqual(out.hasPosition, true);
  assert.strictEqual(out.noPositionMessage, null);
});

test("one uncertain level reads 'District: A or B?'", () => {
  const out = placePathModel(response({
    administrative: [
      match({ place: place("c1", "Country", "country", "Country"), level_name: "Country" }),
      match({ place: null, candidates: [place("d1", "District A", "district", "District"), place("d2", "District B", "district")], level_name: "District", reason: "two polygons touch here" }),
      match({ place: place("c3", "City", "city", "City"), level_name: "City" }),
    ],
  }));
  const labels = out.administrativeRow.map((n) => n.label);
  assert.ok(labels.includes("District: District A or District B?"), `unexpected labels: ${JSON.stringify(labels)}`);
  const uncertain = out.administrativeRow.find((n) => !n.certain)!;
  assert.deepStrictEqual(uncertain.alternatives, ["District A", "District B"]);
  assert.strictEqual(uncertain.reason, "two polygons touch here");
});

test("one missing level is left out, not guessed", () => {
  const out = placePathModel(response({
    administrative: [
      match({ place: place("c1", "Country", "country", "Country"), level_name: "Country" }),
      match({ place: null, candidates: [], level_name: "State", reason: "no boundary imported" }),
      match({ place: place("c3", "City", "city", "City"), level_name: "City" }),
    ],
  }));
  assert.deepStrictEqual(out.administrativeRow.map((n) => n.label), ["City", "Country"]);
});

test("none: only the world, no administrative row", () => {
  const out = placePathModel(response({ administrative: [], reason: "no boundary data imported" }));
  assert.deepStrictEqual(out.administrativeRow, []);
  assert.deepStrictEqual(out.physicalRow.map((n) => n.label), ["My Home"]);
});

test("world without a position shows 'Place on map'", () => {
  const out = placePathModel(response({ position: null, administrative: [] }));
  assert.strictEqual(out.hasPosition, false);
  assert.strictEqual(out.noPositionMessage, "Place on map");
});

test("uncertain node carries source of its primary candidate", () => {
  const out = placePathModel(response({
    administrative: [
      match({ place: null, candidates: [place("d1", "District A", "district", "District", null), place("d2", "District B", "district")], level_name: "District" }),
    ],
  }));
  assert.strictEqual(out.administrativeRow[0].source, null);
});
