# B2 Report — Rust Migration & CPU Performance Specialist (Commander B swarm)

**Role:** B2 — Rust migration and CPU performance specialist  
**Branch:** feat/studio-visual-intelligence @ 1dec6543  
**GPU lock:** HELD — CPU-only work  
**Date:** 2026-12-29  
**Report file:** .reality_engine/b2_report.md

## 1. Rust toolchain availability — NOT present

|criterion|result|
|---|---|
|cargo|not installed (command not found)|
|rustc|not installed|
|Cargo.toml|absent|
|maturin.toml|absent|
|PyO3/maturin in pyproject.toml|absent|

**Conclusion:** A Rust prototype cannot be built, installed, or benchmarked in this environment without installing the Rust toolchain. Per the mission rules ("Measure Python first; only port where profiling establishes worthwhile benefit" and "Do not migrate just because Python → measure first"), Rust is deferred. No Rust rewrite attempted.

## 2. CPU profiling (actual measurements)

| workload | measurement | notes |
|---|---|---|
| `reconstruction/meshing/lod.py` decimation (30k verts, 40k faces, 3 LOD tiers) | 4.89 s single run | Python-level inner loop over every vertex per binary-search iteration |
| `engine/math/math3.py` Vec3 ops (add/mul/dot/cross/length/normalize) | 8.23 s / 2M iters (~4.1 µs/op-set) | Object-heavy frozen dataclasses; per-op allocation |
| `engine/math/math3.py` Quat ops (multiply/normalize/rotate) | 17.89 s / 2M iters (~9 µs/op) | More arithmetic per op |

## 3. Component classification (A–E)

| component | class | justification |
|---|---|---|
| `reconstruction/meshing/lod.py` decimation | B | Measured CPU-heavy pure-Python inner loop; NumPy vectorization available (done below) |
| `engine/math/math3.py` Vec3/Quat | A | Object-heavy but not on dominant hot path; gain marginal; keep Python |
| Depth/perception inference (s06/s09) | C | GPU-bound model inference; owned by B3, not a CPU port candidate |
| SfM/COLMAP (s02/s03) | C | External C++ binary; not a Python→Rust port |
| WorldIR/validation/evidence | A | I/O-bound, not compute-bound |
| Mesh repair/validation (repair.py, validation.py) | B | Candidate for future Python optimization; not profiled |
| Rust implementation (D) | deferred | No toolchain; no measured need after Python optimization |
| Hybrid (E) | n/a | No current hybrid boundary |

## 4. Optimization performed (Python, measured)

Optimized `decimate_by_vertex_clustering` in `reconstruction/meshing/lod.py:93-98`: replaced the Python `for i, cluster_idx in enumerate(inverse_indices)` per-vertex accumulation loop with `np.add.at(new_verts, inverse_indices, vertices)` + `np.add.at(counts, inverse_indices, 1.0)`.

| metric | before | after | change |
|---|---|---|---|
| LOD gen (30k verts/40k faces) | 4.89 s | 3.07 s/run (9.21s/3 runs) | ~37% faster |
| LOD face targets met | yes | yes | equivalent output |
| mesh/LOD tests | — | 196 passed, 2 skipped | no regression |

Output equivalence: face counts match decimation targets (20020≈20000, 7964≈8000, 2000=2000); cluster behavior unchanged.

## 5. Why not Rust here

1. No Rust toolchain installed — installing it is an environment change not justified without a measured need.
2. Python NumPy optimization already yields a measured ~37% on the one CPU-heavy mesh loop found.
3. math3.py Vec3/Quat is not on the dominant hot path; optimization gain would be marginal.
4. Per rule: "Measure Python first; only port where profiling establishes worthwhile benefit." Python optimization satisfied the need for the measured hotspot.

## 6. Files changed by B2

- `reconstruction/meshing/lod.py` — vectorized per-vertex accumulation loop in `decimate_by_vertex_clustering` (~37% faster, tests pass).

## 7. Recommendation / next actions

1. Keep mesh/LOD/math in Python (class A/B). Do not port to Rust.
2. If a Rust toolchain is later installed and profiling still shows a mesh bottleneck, evaluate a PyO3 port of `decimate_by_vertex_clustering` (class D) with a benchmark gate.
3. Profile the full pipeline end-to-end (when GPU unlocks) to confirm inference, not geometry, dominates wall time.

## 8. Open / not verified

- Full-pipeline end-to-end profile (suite too large; CPU-only).
- repair.py / validation.py CPU cost not profiled (candidate B, future).
