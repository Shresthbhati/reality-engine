import { test } from "node:test";
import assert from "node:assert/strict";
import { buildReconstructionQualityReport } from "../../src/lib/studio/quality-dashboard-model.ts";

test("quality dashboard separates camera, geometry, spatial, and processing metrics without fabricating missing values", () => {
  const report = buildReconstructionQualityReport({
    status: {
      world_id: "w1",
      name: "South Building",
      state: "READY_TO_INSPECT",
      state_label: "Ready",
      in_progress: false,
      job: { id: "j1", status: "succeeded", stage: null, session_id: "s1", created_at: null },
      has_model: true,
      model: {
        version_id: "v1",
        level: 1,
        level_name: "Sparse",
        model_state: "PARTIAL",
        outcome: "partial",
        attempts: [],
        scale: { state: "relative" },
        images_used: 32,
        images_registered: 25,
      },
      evidence: [],
      versions: [],
      guidance: [],
      quality: [],
    } as never,
    world: {
      id: "w1",
      entities: {
        b1: { id: "b1", type: "building", provenance: "OBSERVED" },
        r1: { id: "r1", type: "room", provenance: "RECONSTRUCTED", confidence: 0.8 },
        w1: { id: "w1", type: "wall", provenance: "INFERRED", confidence: 0.35, geometry_ids: [] },
      },
      geometries: {
        g1: { id: "g1", type: "mesh", vertex_count: 5313, triangle_count: 10380, bounds_min: { x: 0, y: 0, z: 0 }, bounds_max: { x: 1, y: 1, z: 1 } },
      },
    },
    points: null,
    mesh: null,
    cameras: null,
    stages: [{ name: "sfm", status: "succeeded", durationS: 12.5, attempt: 1, warnings: [], error: null }] as never,
  });

  const camRatio = report.camera.find((r) => r.id === "cam-ratio");
  assert.equal(camRatio?.value, "78.1%");
  const reproj = report.camera.find((r) => r.id === "cam-reproj");
  assert.equal(reproj?.provenance, "not_available");

  assert.equal(report.geometry.find((r) => r.id === "geom-mesh-verts")?.value, "5,313");
  assert.equal(report.geometry.find((r) => r.id === "geom-mesh-tris")?.value, "10,380");
  assert.equal(report.spatial.find((r) => r.id === "sp-nogeom")?.value, "1");
  assert.equal(report.spatial.find((r) => r.id === "sp-uncertain")?.value, "1");
  assert.equal(report.confidence.measured, 1);
  assert.equal(report.confidence.reconstructed, 1);
  assert.equal(report.confidence.estimated, 1);
  assert.equal(report.processing.find((r) => r.id === "proc-time")?.value, "12.5s");
});
