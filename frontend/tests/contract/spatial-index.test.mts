import { test } from "node:test";
import assert from "node:assert/strict";
import { buildLodPointSubset, buildSpatialChunks, queryChunksInBox, selectLodStride } from "../../src/lib/viewport/spatial-index.ts";

test("buildSpatialChunks partitions 100k points into octree chunks and supports box queries + LOD stride", () => {
  const count = 100_000;
  const positions = new Float32Array(count * 3);
  for (let i = 0; i < count; i++) {
    positions[i * 3] = (i % 100) * 0.5;
    positions[i * 3 + 1] = ((i / 100) % 20) * 0.3;
    positions[i * 3 + 2] = Math.floor(i / 2000) * 0.5;
  }

  const { chunks, stats } = buildSpatialChunks(positions, { maxPointsPerLeaf: 10_000, maxDepth: 4 });
  assert.equal(stats.totalPoints, count);
  assert.ok(chunks.length > 1, "expected multiple octree chunks");
  assert.equal(
    chunks.reduce((acc, c) => acc + c.pointCount, 0),
    count,
  );

  const sub = queryChunksInBox(chunks, { minX: 0, minY: 0, minZ: 0, maxX: 10, maxY: 3, maxZ: 10 });
  assert.ok(sub.length > 0 && sub.length < chunks.length);

  assert.equal(selectLodStride(1.0, 10.0, 5_000), 1);
  assert.equal(selectLodStride(150.0, 10.0, 5_000), 16);

  const lod = buildLodPointSubset(positions, [0, 0, 0], 12_000);
  assert.ok(lod.renderedPoints <= 12_000 && lod.renderedPoints > 0);
  assert.ok(lod.chunkCount > 1);
});
