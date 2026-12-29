//! Reality Engine Native - Point-Cloud Registration Kernel
//!
//! High-performance CPU kernels for point-cloud processing, registration,
//! and geometric operations. Exposed to Python via PyO3.
//!
//! This module provides the foundational geometry primitives that Python
//! code can call for accelerated point-cloud operations.

use pyo3::prelude::*;
use pyo3::types::PyList;
use nalgebra::{Matrix4, Point3, Vector3, Rotation3, Translation3, Isometry3};
use rayon::prelude::*;
use ndarray::{Array2, ArrayView2};

/// Point cloud representation for efficient processing.
#[pyclass]
#[derive(Clone)]
pub struct PointCloud {
    #[pyo3(get)]
    pub points: Vec<[f64; 3]>,
    #[pyo3(get)]
    pub normals: Vec<[f64; 3]>,
    #[pyo3(get)]
    pub colors: Vec<[f64; 3]>,
}

#[pymethods]
impl PointCloud {
    #[new]
    fn new(points: Vec<[f64; 3]>) -> Self {
        let n = points.len();
        PointCloud {
            points,
            normals: vec![[0.0, 0.0, 0.0]; n],
            colors: vec![[1.0, 1.0, 1.0]; n],
        }
    }

    fn __len__(&self) -> usize {
        self.points.len()
    }

    fn transform(&self, matrix: Vec<f64>) -> PointCloud {
        // matrix is 4x4 row-major
        let mut new_points = Vec::with_capacity(self.points.len());
        for p in &self.points {
            let x = matrix[0] * p[0] + matrix[1] * p[1] + matrix[2] * p[2] + matrix[3];
            let y = matrix[4] * p[0] + matrix[5] * p[1] + matrix[6] * p[2] + matrix[7];
            let z = matrix[8] * p[0] + matrix[9] * p[1] + matrix[10] * p[2] + matrix[11];
            let w = matrix[12] * p[0] + matrix[13] * p[1] + matrix[14] * p[2] + matrix[15];
            if w.abs() > 1e-12 {
                new_points.push([x / w, y / w, z / w]);
            } else {
                new_points.push([x, y, z]);
            }
        }
        PointCloud {
            points: new_points,
            normals: self.normals.clone(),
            colors: self.colors.clone(),
        }
    }

    fn centroid(&self) -> [f64; 3] {
        if self.points.is_empty() {
            return [0.0, 0.0, 0.0];
        }
        let mut sum = [0.0f64; 3];
        for p in &self.points {
            sum[0] += p[0];
            sum[1] += p[1];
            sum[2] += p[2];
        }
        let n = self.points.len() as f64;
        [sum[0] / n, sum[1] / n, sum[2] / n]
    }

    fn bounding_box(&self) -> ([f64; 3], [f64; 3]) {
        if self.points.is_empty() {
            return ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]);
        }
        let mut min = [f64::MAX; 3];
        let mut max = [f64::MIN; 3];
        for p in &self.points {
            for i in 0..3 {
                if p[i] < min[i] { min[i] = p[i]; }
                if p[i] > max[i] { max[i] = p[i]; }
            }
        }
        (min, max)
    }
}

/// Compute Euclidean distance between two points.
#[pyfunction]
fn distance(p1: [f64; 3], p2: [f64; 3]) -> f64 {
    let dx = p1[0] - p2[0];
    let dy = p1[1] - p2[1];
    let dz = p1[2] - p2[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

/// Compute point-to-plane distance.
#[pyfunction]
fn point_to_plane_distance(point: [f64; 3], normal: [f64; 3], d: f64) -> f64 {
    normal[0] * point[0] + normal[1] * point[1] + normal[2] * point[2] + d
}

/// Voxel grid downsampling.
/// Returns averaged (centroid) positions, one per voxel (matching Python semantics).
#[pyfunction]
fn voxel_downsample(points: Vec<[f64; 3]>, voxel_size: f64) -> Vec<[f64; 3]> {
    if voxel_size <= 0.0 || points.is_empty() {
        return points;
    }
    let inv = 1.0 / voxel_size;
    use std::collections::HashMap;
    // Accumulate sum and count per voxel
    let mut sums: HashMap<(i64, i64, i64), [f64; 3]> = HashMap::new();
    let mut counts: HashMap<(i64, i64, i64), usize> = HashMap::new();
    // Track insertion order for deterministic output
    let mut order: Vec<(i64, i64, i64)> = Vec::new();
    for p in &points {
        let key = (
            (p[0] * inv).floor() as i64,
            (p[1] * inv).floor() as i64,
            (p[2] * inv).floor() as i64,
        );
        if !sums.contains_key(&key) {
            sums.insert(key, [0.0, 0.0, 0.0]);
            counts.insert(key, 0);
            order.push(key);
        }
        let s = sums.get_mut(&key).unwrap();
        s[0] += p[0];
        s[1] += p[1];
        s[2] += p[2];
        *counts.get_mut(&key).unwrap() += 1;
    }
    // Sort keys for deterministic output (matching Python sorted order)
    let mut sorted_keys = order.clone();
    sorted_keys.sort();
    sorted_keys.dedup();
    let mut result = Vec::with_capacity(sorted_keys.len());
    for key in &sorted_keys {
        let s = sums.get(key).unwrap();
        let c = *counts.get(key).unwrap() as f64;
        result.push([s[0] / c, s[1] / c, s[2] / c]);
    }
    result
}

/// Compute nearest neighbor indices using brute force.
/// Returns (indices, distances) for each query point.
#[pyfunction]
fn nearest_neighbors(
    source: Vec<[f64; 3]>,
    target: Vec<[f64; 3]>,
) -> (Vec<usize>, Vec<f64>) {
    let mut indices = Vec::with_capacity(source.len());
    let mut distances = Vec::with_capacity(source.len());
    for s in &source {
        let mut best_idx = 0;
        let mut best_dist = f64::MAX;
        for (j, t) in target.iter().enumerate() {
            let dx = s[0] - t[0];
            let dy = s[1] - t[1];
            let dz = s[2] - t[2];
            let d = dx * dx + dy * dy + dz * dz;
            if d < best_dist {
                best_dist = d;
                best_idx = j;
            }
        }
        indices.push(best_idx);
        distances.push(best_dist.sqrt());
    }
    (indices, distances)
}

/// Parallel nearest neighbor search using rayon.
#[pyfunction]
fn nearest_neighbors_parallel(
    source: Vec<[f64; 3]>,
    target: Vec<[f64; 3]>,
) -> (Vec<usize>, Vec<f64>) {
    let results: Vec<(usize, f64)> = source
        .par_iter()
        .map(|s| {
            let mut best_idx = 0;
            let mut best_dist = f64::MAX;
            for (j, t) in target.iter().enumerate() {
                let dx = s[0] - t[0];
                let dy = s[1] - t[1];
                let dz = s[2] - t[2];
                let d = dx * dx + dy * dy + dz * dz;
                if d < best_dist {
                    best_dist = d;
                    best_idx = j;
                }
            }
            (best_idx, best_dist.sqrt())
        })
        .collect();
    let indices: Vec<usize> = results.iter().map(|r| r.0).collect();
    let distances: Vec<f64> = results.iter().map(|r| r.1).collect();
    (indices, distances)
}

/// Compute point-to-point ICP registration.
/// Returns (rotation 3x3 flattened, translation 3, rmse, iterations).
#[pyfunction]
fn icp_point_to_point(
    source: Vec<[f64; 3]>,
    target: Vec<[f64; 3]>,
    max_iterations: usize,
    tolerance: f64,
) -> (Vec<f64>, Vec<f64>, f64, usize) {
    if source.is_empty() || target.is_empty() {
        return (vec![1.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0,1.0], vec![0.0,0.0,0.0], f64::MAX, 0);
    }

    let mut r = [[1.0f64, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let mut t = [0.0f64; 3];
    let mut prev_rmse = f64::MAX;

    for iter in 0..max_iterations {
        // Transform source
        let transformed: Vec<[f64; 3]> = source.iter().map(|p| {
            [
                r[0][0]*p[0] + r[0][1]*p[1] + r[0][2]*p[2] + t[0],
                r[1][0]*p[0] + r[1][1]*p[1] + r[1][2]*p[2] + t[1],
                r[2][0]*p[0] + r[2][1]*p[1] + r[2][2]*p[2] + t[2],
            ]
        }).collect();

        // Find nearest neighbors
        let (indices, distances) = nearest_neighbors_parallel(transformed.clone(), target.clone());

        // Compute RMSE
        let rmse: f64 = distances.iter().map(|d| d * d).sum::<f64>() / distances.len() as f64;
        let rmse = rmse.sqrt();

        if (prev_rmse - rmse).abs() < tolerance {
            // Flatten rotation
            let rot_flat = vec![r[0][0], r[0][1], r[0][2], r[1][0], r[1][1], r[1][2], r[2][0], r[2][1], r[2][2]];
            return (rot_flat, t.to_vec(), rmse, iter + 1);
        }
        prev_rmse = rmse;

        // Compute centroids
        let mut src_centroid = [0.0f64; 3];
        let mut tgt_centroid = [0.0f64; 3];
        for (i, p) in transformed.iter().enumerate() {
            let ti = indices[i];
            for j in 0..3 {
                src_centroid[j] += p[j];
                tgt_centroid[j] += target[ti][j];
            }
        }
        let n = transformed.len() as f64;
        for j in 0..3 {
            src_centroid[j] /= n;
            tgt_centroid[j] /= n;
        }

        // Compute cross-covariance
        let mut h = [[0.0f64; 3]; 3];
        for (i, p) in transformed.iter().enumerate() {
            let ti = indices[i];
            for a in 0..3 {
                for b in 0..3 {
                    h[a][b] += (p[a] - src_centroid[a]) * (target[ti][b] - tgt_centroid[b]);
                }
            }
        }

        // SVD of H (simplified: use trace-based rotation for small problems)
        // For a proper implementation, use nalgebra's SVD
        let h_mat = nalgebra::Matrix3::new(
            h[0][0], h[0][1], h[0][2],
            h[1][0], h[1][1], h[1][2],
            h[2][0], h[2][1], h[2][2],
        );
        let svd = h_mat.svd(true, true);
        let u = svd.u.unwrap();
        let v = svd.v_t.unwrap().transpose();
        let r_new = v * u.transpose();

        // Check determinant
        let det = r_new.determinant();
        let r_new = if det < 0.0 {
            // Reflection case: flip last column
            let mut r = r_new;
            r[(0, 2)] = -r[(0, 2)];
            r[(1, 2)] = -r[(1, 2)];
            r[(2, 2)] = -r[(2, 2)];
            r
        } else {
            r_new
        };

        // Update rotation and translation (compose with existing transform)
        // r_new is the incremental rotation; compose: R = R_new @ R, t = R_new @ t + t_new
        let t_new: [f64; 3] = [
            tgt_centroid[0] - (r_new[(0,0)]*src_centroid[0] + r_new[(0,1)]*src_centroid[1] + r_new[(0,2)]*src_centroid[2]),
            tgt_centroid[1] - (r_new[(1,0)]*src_centroid[0] + r_new[(1,1)]*src_centroid[1] + r_new[(1,2)]*src_centroid[2]),
            tgt_centroid[2] - (r_new[(2,0)]*src_centroid[0] + r_new[(2,1)]*src_centroid[1] + r_new[(2,2)]*src_centroid[2]),
        ];
        // Compose: new_r = r_new @ r, new_t = r_new @ t + t_new
        let mut new_r = [[0.0f64; 3]; 3];
        let mut new_t = [0.0f64; 3];
        for a in 0..3 {
            for b in 0..3 {
                new_r[a][b] = r_new[(a,0)]*r[0][b] + r_new[(a,1)]*r[1][b] + r_new[(a,2)]*r[2][b];
            }
        }
        for j in 0..3 {
            new_t[j] = r_new[(j,0)]*t[0] + r_new[(j,1)]*t[1] + r_new[(j,2)]*t[2] + t_new[j];
        }
        for a in 0..3 {
            for b in 0..3 {
                r[a][b] = new_r[a][b];
            }
        }
        for j in 0..3 {
            t[j] = new_t[j];
        }
    }

    let rot_flat = vec![r[0][0], r[0][1], r[0][2], r[1][0], r[1][1], r[1][2], r[2][0], r[2][1], r[2][2]];
    (rot_flat, t.to_vec(), prev_rmse, max_iterations)
}

/// Compute RMS error between two point sets after applying transform.
#[pyfunction]
fn compute_rmse(
    source: Vec<[f64; 3]>,
    target: Vec<[f64; 3]>,
    rotation: Vec<f64>,
    translation: Vec<f64>,
) -> f64 {
    let mut sum_sq = 0.0;
    let (indices, _) = nearest_neighbors_parallel(
        source.iter().map(|p| {
            [
                rotation[0]*p[0] + rotation[1]*p[1] + rotation[2]*p[2] + translation[0],
                rotation[3]*p[0] + rotation[4]*p[1] + rotation[5]*p[2] + translation[1],
                rotation[6]*p[0] + rotation[7]*p[1] + rotation[8]*p[2] + translation[2],
            ]
        }).collect(),
        target.clone(),
    );
    // Recompute distances
    for (i, p) in source.iter().enumerate() {
        let tp = [
            rotation[0]*p[0] + rotation[1]*p[1] + rotation[2]*p[2] + translation[0],
            rotation[3]*p[0] + rotation[4]*p[1] + rotation[5]*p[2] + translation[1],
            rotation[6]*p[0] + rotation[7]*p[1] + rotation[8]*p[2] + translation[2],
        ];
        let ti = indices[i];
        let dx = tp[0] - target[ti][0];
        let dy = tp[1] - target[ti][1];
        let dz = tp[2] - target[ti][2];
        sum_sq += dx*dx + dy*dy + dz*dz;
    }
    (sum_sq / source.len() as f64).sqrt()
}

/// Voxel grid statistics.
#[pyfunction]
fn voxel_stats(points: Vec<[f64; 3]>, voxel_size: f64) -> (usize, f64, f64) {
    let keep = voxel_downsample(points.clone(), voxel_size);
    let ratio = keep.len() as f64 / points.len() as f64;
    (keep.len(), ratio, voxel_size)
}

/// Module initialization.
#[pymodule]
fn reality_engine_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PointCloud>()?;
    m.add_function(wrap_pyfunction!(distance, m)?)?;
    m.add_function(wrap_pyfunction!(point_to_plane_distance, m)?)?;
    m.add_function(wrap_pyfunction!(voxel_downsample, m)?)?;
    m.add_function(wrap_pyfunction!(nearest_neighbors, m)?)?;
    m.add_function(wrap_pyfunction!(nearest_neighbors_parallel, m)?)?;
    m.add_function(wrap_pyfunction!(icp_point_to_point, m)?)?;
    m.add_function(wrap_pyfunction!(compute_rmse, m)?)?;
    m.add_function(wrap_pyfunction!(voxel_stats, m)?)?;
    Ok(())
}
