import { test } from "node:test";
import assert from "node:assert/strict";
import { formatMeasurementsCsv, formatMeasurementsJson } from "../../src/lib/viewport/measurement-export.ts";

test("measurement export preserves relative/gauge units, uncertainty, and state", () => {
  const rows = [
    {
      id: "m1",
      kind: "distance",
      label: "North wall",
      value: 4.25,
      unit: "model_units",
      uncertainty: null,
      state: "RECONSTRUCTED",
      method: "point_pick",
    },
  ];
  const json = JSON.parse(formatMeasurementsJson(rows, { worldId: "w1", scaleState: "relative", coordinateFrame: null }));
  assert.equal(json.scale_state, "relative");
  assert.equal(json.coordinate_frame, "not_recorded");
  assert.equal(json.measurements[0].unit, "model units");
  assert.equal(json.measurements[0].uncertainty, null);

  const csv = formatMeasurementsCsv(rows);
  assert.match(csv, /m1,distance,North wall,4\.25,,model units,,RECONSTRUCTED,point_pick/);
});
