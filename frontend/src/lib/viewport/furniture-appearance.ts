/**
 * TX06: photo textures on the faces of fitted (box-built, ESTIMATED) furniture. Same face order as the glTF exporter's
 * `_furniture_faces`: 8 vertices per part, corner i taking the high side of local axis a when bit a of i is set.
 */
import { atlasProjector } from "./room-shell-model.ts";

export interface FitMesh { vertices: number[]; faces: number[] }
export interface FitRecord { meshUri: string; parts: number; faces: Array<[string, unknown]> }
export interface FitSurfaces {
  /** every triangle of the mesh, so a place no photo saw shows the plain object under the pictures */
  plain: number[];
  textured: Array<{ uri: string; positions: number[]; uvs: number[] }>;
}

type Props = Record<string, unknown>;

/** Null unless the record was made for the geometry being drawn (the first) and holds at least one picture. */
export function furnitureRecord(world: unknown, entityId: string): FitRecord | null {
  const w = world as { entities?: Record<string, { geometry_ids?: string[]; custom_properties?: Props }>; geometries?: Record<string, { data_uri?: string | null }> } | null | undefined;
  const e = w?.entities?.[entityId];
  const rec = e?.custom_properties?.furniture_appearance as { geometry_id?: unknown; parts?: unknown; faces?: Record<string, { texture?: unknown } | null> } | undefined;
  const id = e?.geometry_ids?.[0];
  const meshUri = id ? w?.geometries?.[id]?.data_uri : null;
  if (!rec || rec.geometry_id !== id || !meshUri || !Array.isArray(rec.parts)) return null;
  const faces = Object.entries(rec.faces ?? {}).flatMap(([key, f]): Array<[string, unknown]> => (f?.texture ? [[key, f.texture]] : []));
  return faces.length ? { meshUri, parts: rec.parts.length, faces } : null;
}

/** The backend's MeshData bytes ("RESMSH01", float64 vertices [normals] [uvs], uint32 faces). Null when not that. */
export function parseMesh(buf: ArrayBuffer): FitMesh | null {
  if (buf.byteLength < 20 || new TextDecoder().decode(buf.slice(0, 8)) !== "RESMSH01") return null;
  const d = new DataView(buf);
  const nv = d.getUint32(8, true), nf = d.getUint32(12, true), flags = d.getUint32(16, true);
  const start = 20 + nv * (24 + (flags & 1 ? 24 : 0) + (flags & 2 ? 16 : 0));
  if (start + nf * 12 > buf.byteLength) return null;
  const vertices = Array.from({ length: nv * 3 }, (_, i) => d.getFloat64(20 + i * 8, true));
  const faces = Array.from({ length: nf * 3 }, (_, i) => d.getUint32(start + i * 4, true));
  return faces.every((f) => f < nv) && vertices.every(Number.isFinite) ? { vertices, faces } : null;
}

/** Triangle soup for the viewer. Null when the mesh is not the parts the record was made for. */
export function furnitureSurfaces(mesh: FitMesh, record: FitRecord): FitSurfaces | null {
  if (mesh.vertices.length !== record.parts * 8 * 3) return null;
  const vertex = (i: number) => mesh.vertices.slice(i * 3, i * 3 + 3) as [number, number, number];
  const textured: FitSurfaces["textured"] = [];
  for (const [key, texture] of record.faces) {
    const m = /^part(\d+)\/([xyz])([01])$/.exec(key);
    const projector = atlasProjector({ texture });
    if (!m || !projector || Number(m[1]) >= record.parts) continue;
    const part = Number(m[1]), axis = "xyz".indexOf(m[2]!), side = Number(m[3]);
    const onFace = (v: number) => Math.floor(v / 8) === part && (((v % 8) >> axis) & 1) === side;
    const positions: number[] = [], uvs: number[] = [];
    for (let t = 0; t < mesh.faces.length; t += 3) {
      const tri = mesh.faces.slice(t, t + 3);
      if (!tri.every(onFace)) continue;
      for (const i of tri) {
        positions.push(...vertex(i));
        uvs.push(...projector.project(vertex(i)));
      }
    }
    if (positions.length) textured.push({ uri: projector.uri, positions, uvs });
  }
  return { plain: mesh.faces.flatMap(vertex), textured };
}
