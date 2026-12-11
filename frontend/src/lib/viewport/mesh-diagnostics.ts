/**
 * Topological Mesh Diagnostics (Workstream G).
 *
 * Computes real boundary-edge, non-manifold edge, degenerate triangle,
 * connected-component, and watertightness metrics from triangle index buffers.
 * Never implies watertightness unless verified by topology.
 */
import type { MeshLike } from "./geometry-integrity.ts";

export interface MeshDiagnosticsReport {
  vertexCount: number;
  triangleCount: number;
  boundaryEdgeCount: number;
  nonManifoldEdgeCount: number;
  degenerateTriangleCount: number;
  connectedComponents: number;
  isWatertight: boolean;
}

export function analyzeMeshTopology(mesh: MeshLike | null | undefined): MeshDiagnosticsReport | null {
  if (!mesh || !mesh.positions || !mesh.indices) return null;
  const vertexCount = Math.floor(mesh.positions.length / 3);
  const triangleCount = Math.floor(mesh.indices.length / 3);
  if (vertexCount === 0 || triangleCount === 0) {
    return {
      vertexCount,
      triangleCount,
      boundaryEdgeCount: 0,
      nonManifoldEdgeCount: 0,
      degenerateTriangleCount: 0,
      connectedComponents: 0,
      isWatertight: false,
    };
  }

  const edgeTriangles = new Map<string, number[]>();
  let degenerateTriangleCount = 0;

  const addEdge = (u: number, v: number, triIdx: number) => {
    const a = u < v ? u : v;
    const b = u < v ? v : u;
    const key = `${a}:${b}`;
    let list = edgeTriangles.get(key);
    if (!list) {
      list = [];
      edgeTriangles.set(key, list);
    }
    list.push(triIdx);
  };

  for (let t = 0; t < triangleCount; t++) {
    const i0 = mesh.indices[t * 3];
    const i1 = mesh.indices[t * 3 + 1];
    const i2 = mesh.indices[t * 3 + 2];

    if (
      i0 < 0 || i0 >= vertexCount ||
      i1 < 0 || i1 >= vertexCount ||
      i2 < 0 || i2 >= vertexCount ||
      i0 === i1 || i1 === i2 || i0 === i2
    ) {
      degenerateTriangleCount++;
      continue;
    }

    // Area check (squared cross product magnitude)
    const ax = mesh.positions[i0 * 3];
    const ay = mesh.positions[i0 * 3 + 1];
    const az = mesh.positions[i0 * 3 + 2];
    const bx = mesh.positions[i1 * 3] - ax;
    const by = mesh.positions[i1 * 3 + 1] - ay;
    const bz = mesh.positions[i1 * 3 + 2] - az;
    const cx = mesh.positions[i2 * 3] - ax;
    const cy = mesh.positions[i2 * 3 + 1] - ay;
    const cz = mesh.positions[i2 * 3 + 2] - az;
    const crx = by * cz - bz * cy;
    const cry = bz * cx - bx * cz;
    const crz = bx * cy - by * cx;
    if (crx * crx + cry * cry + crz * crz < 1e-18) {
      degenerateTriangleCount++;
    }

    addEdge(i0, i1, t);
    addEdge(i1, i2, t);
    addEdge(i2, i0, t);
  }

  let boundaryEdgeCount = 0;
  let nonManifoldEdgeCount = 0;
  const adj: number[][] = Array.from({ length: triangleCount }, () => []);

  for (const tris of edgeTriangles.values()) {
    if (tris.length === 1) {
      boundaryEdgeCount++;
    } else if (tris.length > 2) {
      nonManifoldEdgeCount++;
    }
    for (let i = 0; i < tris.length; i++) {
      for (let j = i + 1; j < tris.length; j++) {
        adj[tris[i]].push(tris[j]);
        adj[tris[j]].push(tris[i]);
      }
    }
  }

  const visited = new Uint8Array(triangleCount);
  let connectedComponents = 0;
  const queue: number[] = [];
  for (let t = 0; t < triangleCount; t++) {
    if (visited[t]) continue;
    connectedComponents++;
    visited[t] = 1;
    queue.push(t);
    while (queue.length > 0) {
      const cur = queue.pop()!;
      for (const nxt of adj[cur]) {
        if (!visited[nxt]) {
          visited[nxt] = 1;
          queue.push(nxt);
        }
      }
    }
  }

  const isWatertight =
    triangleCount > 0 &&
    boundaryEdgeCount === 0 &&
    nonManifoldEdgeCount === 0 &&
    degenerateTriangleCount === 0;

  return {
    vertexCount,
    triangleCount,
    boundaryEdgeCount,
    nonManifoldEdgeCount,
    degenerateTriangleCount,
    connectedComponents,
    isWatertight,
  };
}
