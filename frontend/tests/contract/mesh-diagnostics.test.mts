import { test } from "node:test";
import assert from "node:assert/strict";
import { analyzeMeshTopology } from "../../src/lib/viewport/mesh-diagnostics.ts";

test("analyzeMeshTopology detects watertight tetrahedron vs open quad with boundary edges", () => {
  // Closed tetrahedron: 4 verts, 4 tris, 0 boundary, 0 non-manifold, 1 component, watertight
  const tet = analyzeMeshTopology({
    positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1]),
    indices: new Uint32Array([0, 2, 1, 0, 1, 3, 1, 2, 3, 2, 0, 3]),
  });
  assert.equal(tet?.vertexCount, 4);
  assert.equal(tet?.triangleCount, 4);
  assert.equal(tet?.boundaryEdgeCount, 0);
  assert.equal(tet?.nonManifoldEdgeCount, 0);
  assert.equal(tet?.connectedComponents, 1);
  assert.equal(tet?.isWatertight, true);

  // Open single triangle: 3 boundary edges, not watertight
  const openTri = analyzeMeshTopology({
    positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]),
    indices: new Uint32Array([0, 1, 2]),
  });
  assert.equal(openTri?.boundaryEdgeCount, 3);
  assert.equal(openTri?.isWatertight, false);
});
