/**
 * Geometry integrity validation (Program 2):
 * Detects NaN/Infinity coordinates, out-of-range triangle indices, empty buffers,
 * and missing normals before rendering or computing metrics.
 */
export interface MeshLike {
  positions: Float32Array;
  indices: Uint32Array;
  normals?: Float32Array | null;
}

export interface GeometryIntegrityReport {
  valid: boolean;
  warnings: string[];
  errors: string[];
  invalidCoordinateCount: number;
  outOfRangeIndexCount: number;
}

export function validatePointCloudIntegrity(positions: Float32Array | null | undefined): GeometryIntegrityReport {
  if (!positions) {
    return { valid: true, warnings: [], errors: [], invalidCoordinateCount: 0, outOfRangeIndexCount: 0 };
  }
  if (positions.length === 0) {
    return {
      valid: false,
      warnings: [],
      errors: ["Point cloud buffer is empty."],
      invalidCoordinateCount: 0,
      outOfRangeIndexCount: 0,
    };
  }
  let invalidCoordinateCount = 0;
  for (let i = 0; i < positions.length; i++) {
    if (!Number.isFinite(positions[i])) invalidCoordinateCount++;
  }
  const errors: string[] = [];
  if (invalidCoordinateCount > 0) {
    errors.push(`Point cloud contains ${invalidCoordinateCount} non-finite (NaN/Infinity) coordinate values.`);
  }
  return {
    valid: errors.length === 0,
    warnings: [],
    errors,
    invalidCoordinateCount,
    outOfRangeIndexCount: 0,
  };
}

export function validateMeshIntegrity(mesh: MeshLike | null | undefined): GeometryIntegrityReport {
  if (!mesh) {
    return { valid: true, warnings: [], errors: [], invalidCoordinateCount: 0, outOfRangeIndexCount: 0 };
  }
  const { positions, indices, normals } = mesh;
  const errors: string[] = [];
  const warnings: string[] = [];

  if (!positions || positions.length === 0) {
    errors.push("Mesh vertex buffer is empty.");
    return { valid: false, warnings, errors, invalidCoordinateCount: 0, outOfRangeIndexCount: 0 };
  }

  let invalidCoordinateCount = 0;
  for (let i = 0; i < positions.length; i++) {
    if (!Number.isFinite(positions[i])) invalidCoordinateCount++;
  }
  if (invalidCoordinateCount > 0) {
    errors.push(`Mesh contains ${invalidCoordinateCount} non-finite (NaN/Infinity) vertex coordinates.`);
  }

  const vertexCount = Math.floor(positions.length / 3);
  let outOfRangeIndexCount = 0;
  let degenerateTriangleCount = 0;
  if (!indices || indices.length === 0) {
    errors.push("Mesh triangle index buffer is empty.");
  } else {
    for (let i = 0; i < indices.length; i++) {
      const idx = indices[i];
      if (idx < 0 || idx >= vertexCount) outOfRangeIndexCount++;
    }
    if (outOfRangeIndexCount > 0) {
      errors.push(`Mesh contains ${outOfRangeIndexCount} out-of-range triangle indices (vertexCount=${vertexCount}).`);
    }
    for (let i = 0; i + 2 < indices.length; i += 3) {
      const a = indices[i];
      const b = indices[i + 1];
      const c = indices[i + 2];
      if (a === b || b === c || a === c) {
        degenerateTriangleCount++;
      }
    }
    if (degenerateTriangleCount > 0) {
      warnings.push(`Mesh contains ${degenerateTriangleCount} degenerate (repeated-vertex) triangles.`);
    }
  }

  if (!normals || normals.length === 0) {
    warnings.push("Mesh has no recorded vertex normals.");
  }

  return {
    valid: errors.length === 0,
    warnings,
    errors,
    invalidCoordinateCount,
    outOfRangeIndexCount,
  };
}

export function validateWorldGeometries(
  geometries: Record<string, { bounds_min?: { x: number; y: number; z: number }; bounds_max?: { x: number; y: number; z: number }; length_units?: string; is_physically_metric?: boolean }> | undefined,
): { errors: string[]; warnings: string[] } {
  const errors: string[] = [];
  const warnings: string[] = [];
  if (!geometries) return { errors, warnings };

  let sawMetric = false;
  let sawGauge = false;
  for (const [id, g] of Object.entries(geometries)) {
    if (g.is_physically_metric === false || g.length_units === "sfm_gauge") {
      sawGauge = true;
      if (g.is_physically_metric === false && g.length_units === "meter") {
        errors.push(`Geometry ${id} has inconsistent unit metadata (is_physically_metric=false with length_units='meter').`);
      }
    } else if (g.length_units === "meter" || g.is_physically_metric === true) {
      sawMetric = true;
    }
    if (g.bounds_min && g.bounds_max) {
      const vals = [g.bounds_min.x, g.bounds_min.y, g.bounds_min.z, g.bounds_max.x, g.bounds_max.y, g.bounds_max.z];
      if (!vals.every(Number.isFinite)) {
        errors.push(`Geometry ${id} has non-finite bounding volume coordinates.`);
      } else if (
        g.bounds_min.x > g.bounds_max.x ||
        g.bounds_min.y > g.bounds_max.y ||
        g.bounds_min.z > g.bounds_max.z
      ) {
        errors.push(`Geometry ${id} has inverted bounding volume (bounds_min > bounds_max).`);
      }
    }
  }
  if (sawMetric && sawGauge) {
    warnings.push("World mixes metric and non-metric (sfm_gauge) geometries.");
  }
  return { errors, warnings };
}
