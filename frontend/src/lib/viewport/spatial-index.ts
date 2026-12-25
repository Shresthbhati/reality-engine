/**
 * Spatial Partitioning, Octree Chunking & LOD Selection (Workstream L).
 *
 * Partitions large Float32Array point clouds into axis-aligned spatial chunks
 * with per-chunk bounding boxes and distance-based LOD stride selection,
 * enabling frustum/box queries and progressive rendering without keeping
 * unbounded full-density GPU buffers resident.
 */

export interface Box3Bounds {
  minX: number;
  minY: number;
  minZ: number;
  maxX: number;
  maxY: number;
  maxZ: number;
}

export interface SpatialChunk {
  id: string;
  bounds: Box3Bounds;
  /** Indices into the source point array (point index, not float offset). */
  pointIndices: Uint32Array;
  pointCount: number;
}

export interface OctreeStats {
  totalPoints: number;
  chunkCount: number;
  maxDepthUsed: number;
  buildMs: number;
}

function computeBounds(positions: Float32Array, indices: Uint32Array): Box3Bounds {
  let minX = Infinity;
  let minY = Infinity;
  let minZ = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  let maxZ = -Infinity;
  for (let i = 0; i < indices.length; i++) {
    const base = indices[i] * 3;
    const x = positions[base];
    const y = positions[base + 1];
    const z = positions[base + 2];
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) continue;
    if (x < minX) minX = x;
    if (y < minY) minY = y;
    if (z < minZ) minZ = z;
    if (x > maxX) maxX = x;
    if (y > maxY) maxY = y;
    if (z > maxZ) maxZ = z;
  }
  return { minX, minY, minZ, maxX, maxY, maxZ };
}

export function boxesIntersect(a: Box3Bounds, b: Box3Bounds): boolean {
  return (
    a.minX <= b.maxX && a.maxX >= b.minX &&
    a.minY <= b.maxY && a.maxY >= b.minY &&
    a.minZ <= b.maxZ && a.maxZ >= b.minZ
  );
}

export function selectLodStride(distanceToChunkM: number, chunkExtentM: number, pointCount: number, maxPointsPerChunk = 50_000): number {
  const ratio = chunkExtentM > 0 ? distanceToChunkM / chunkExtentM : 1;
  let lodStride = 1;
  if (ratio > 12) lodStride = 16;
  else if (ratio > 6) lodStride = 8;
  else if (ratio > 3) lodStride = 4;
  else if (ratio > 1.5) lodStride = 2;

  const minStrideForBudget = Math.max(1, Math.ceil(pointCount / maxPointsPerChunk));
  return Math.max(lodStride, minStrideForBudget);
}

export function buildSpatialChunks(
  positions: Float32Array,
  options: { maxPointsPerLeaf?: number; maxDepth?: number } = {},
): { chunks: SpatialChunk[]; stats: OctreeStats } {
  const t0 = performance.now();
  const totalPoints = Math.floor(positions.length / 3);
  const maxLeaf = options.maxPointsPerLeaf ?? 25_000;
  const maxDepth = options.maxDepth ?? 6;

  if (totalPoints === 0) {
    return {
      chunks: [],
      stats: { totalPoints: 0, chunkCount: 0, maxDepthUsed: 0, buildMs: 0 },
    };
  }

  const allIndices = new Uint32Array(totalPoints);
  for (let i = 0; i < totalPoints; i++) allIndices[i] = i;

  const rootBounds = computeBounds(positions, allIndices);
  const chunks: SpatialChunk[] = [];
  let maxDepthUsed = 0;

  const split = (indices: Uint32Array, bounds: Box3Bounds, depth: number, prefix: string) => {
    if (depth > maxDepthUsed) maxDepthUsed = depth;
    if (indices.length <= maxLeaf || depth >= maxDepth) {
      chunks.push({
        id: prefix,
        bounds,
        pointIndices: indices,
        pointCount: indices.length,
      });
      return;
    }

    const midX = (bounds.minX + bounds.maxX) / 2;
    const midY = (bounds.minY + bounds.maxY) / 2;
    const midZ = (bounds.minZ + bounds.maxZ) / 2;

    const buckets: number[][] = [[], [], [], [], [], [], [], []];
    for (let i = 0; i < indices.length; i++) {
      const idx = indices[i];
      const base = idx * 3;
      const x = positions[base];
      const y = positions[base + 1];
      const z = positions[base + 2];
      const oct =
        (x >= midX ? 1 : 0) |
        (y >= midY ? 2 : 0) |
        (z >= midZ ? 4 : 0);
      buckets[oct].push(idx);
    }

    for (let o = 0; o < 8; o++) {
      if (buckets[o].length === 0) continue;
      const subIndices = Uint32Array.from(buckets[o]);
      const subBounds = computeBounds(positions, subIndices);
      split(subIndices, subBounds, depth + 1, `${prefix}.${o}`);
    }
  };

  split(allIndices, rootBounds, 0, "root");
  return {
    chunks,
    stats: {
      totalPoints,
      chunkCount: chunks.length,
      maxDepthUsed,
      buildMs: performance.now() - t0,
    },
  };
}

export function queryChunksInBox(chunks: readonly SpatialChunk[], query: Box3Bounds): SpatialChunk[] {
  return chunks.filter((c) => boxesIntersect(c.bounds, query));
}

/**
 * Select a distance-based LOD subset of points across spatial octree chunks
 * within `maxBudget` points, preserving full density near `cameraPos` and
 * progressively coarsening distant chunks.
 */
export function buildLodPointSubset(
  positions: Float32Array,
  cameraPos: [number, number, number],
  maxBudget = 1_500_000,
): { positions: Float32Array; chunkCount: number; renderedPoints: number } {
  const totalPoints = Math.floor(positions.length / 3);
  if (totalPoints <= maxBudget) {
    return { positions, chunkCount: 1, renderedPoints: totalPoints };
  }

  const { chunks } = buildSpatialChunks(positions, {
    maxPointsPerLeaf: Math.max(10_000, Math.ceil(totalPoints / 64)),
    maxDepth: 4,
  });

  const selected: number[] = [];
  for (const c of chunks) {
    const cx = (c.bounds.minX + c.bounds.maxX) / 2;
    const cy = (c.bounds.minY + c.bounds.maxY) / 2;
    const cz = (c.bounds.minZ + c.bounds.maxZ) / 2;
    const dist = Math.hypot(cx - cameraPos[0], cy - cameraPos[1], cz - cameraPos[2]);
    const extent = Math.max(
      c.bounds.maxX - c.bounds.minX,
      c.bounds.maxY - c.bounds.minY,
      c.bounds.maxZ - c.bounds.minZ,
      0.1,
    );
    const perChunkBudget = Math.max(256, Math.floor((c.pointCount / totalPoints) * maxBudget));
    const stride = selectLodStride(dist, extent, c.pointCount, perChunkBudget);
    for (let i = 0; i < c.pointIndices.length; i += stride) {
      if (selected.length >= maxBudget) break;
      selected.push(c.pointIndices[i]);
    }
    if (selected.length >= maxBudget) break;
  }

  const out = new Float32Array(selected.length * 3);
  for (let i = 0; i < selected.length; i++) {
    const src = selected[i] * 3;
    out[i * 3] = positions[src];
    out[i * 3 + 1] = positions[src + 1];
    out[i * 3 + 2] = positions[src + 2];
  }
  return { positions: out, chunkCount: chunks.length, renderedPoints: selected.length };
}
