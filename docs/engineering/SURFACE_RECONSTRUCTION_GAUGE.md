# Surface Reconstruction in the Declared SfM Gauge

## The defect

`_mesh_stage` (in `engine/pipeline/vertical_slice.py`) returned

```
skipped: "world is not METRIC-scale -- meshing unit-less points would silently claim meters"
```

for every capture whose scale is `relative`. Every real dataset in this repository is `relative`
(`docs/benchmarks/real_photo_production_south_building_*.json`), so **the product could not produce a surface from a
real capture without a survey** — the stage existed, was tested, and was unreachable in practice.

The protection was right (a mesh labelled in metres when the world is not metric is a lie). The conclusion was wrong:
a gauge surface is a useful object as long as it is *labelled* as gauge.

## The change

* `VerticalSliceOptions.mesh_allow_relative_scale: bool = False` — opt-in. Default behaviour is unchanged.
* `VerticalSliceOptions.mesh_voxel_relative_fraction: float = 0.005` — in gauge mode the voxel size is a fraction of
  the cloud's bounding-box diagonal. A metre constant is meaningless in gauge units (0.02 in a 68-unit scene is
  ~3000x too fine and would explode Poisson). Metric mode still uses `mesh_voxel_size_m`.
* The mesh artifact is re-labelled `units="sfm_gauge"` before it is stored (`MeshData` defaults to `"meter"`).
* WorldIR geometry metadata now carries `scale_state`, `length_units`, `is_physically_metric`, `voxel_size`,
  `voxel_size_basis` next to the mesh.
* `reconstruction/meshing/mesh.py::mesh_summary` names the extent key by the unit the mesh declares: `extent_m` only
  for a metric mesh, `extent` otherwise (it used to say `extent_m` for any mesh).

Nothing is repaired, smoothed or filled. The mesh is what Poisson produced from the observed points.

## Real-data result (`docs/benchmarks/gauge_mesh_south_building.json`)

Input: the committed COLMAP sparse model of the South Building photographs — 32 posed images, 61,514 triangulated
points, all in the unanchored SfM gauge. Real COLMAP 4.2.0 (`poisson_mesher`), RTX 4050 workstation.

| fact | value |
|---|---|
| status | `ran` (exit 0 from the script) |
| wall time | 57.5 s |
| input points | 61,514 sparse |
| after voxel (0.005 x 67.9-unit diagonal = 0.3396) | 804 |
| after statistical outlier removal | 793 (11 removed) |
| after camera-envelope filter | 625 (168 removed) |
| vertices | 5,313 |
| triangles | 10,380 |
| degenerate triangles | 4 |
| non-manifold edges | 0 |
| boundary edges | 234 (open surface — trimmed Poisson is not watertight) |
| `units` | `sfm_gauge` |
| `is_physically_metric` | `false` |
| bounds (gauge) | min (-7.17, -4.95, -5.36) · max (4.89, 2.83, 6.69) |

The mesh is coarse by construction: it is a surface over **sparse** SfM points, not over the 126k-point dense cloud
(that cloud is not persisted in the committed artifacts). Do not read this as a dense reconstruction quality number.

## Tests

`tests/test_meshing_pipeline.py::TestGaugeAwareMeshing` (3 new):

* `test_relative_world_still_skips_without_the_flag` — default is unchanged; the skip note now names the opt-in.
* `test_relative_world_meshes_in_the_declared_gauge_when_allowed` — status `ran`, `length_units="sfm_gauge"`,
  `is_physically_metric=False`, artifact `units="sfm_gauge"`, extent key is `extent` (not `extent_m`).
* `test_metric_world_claims_metres_and_keeps_the_metric_voxel` — a metric world still reports metres and `extent_m`.

Run: `pytest tests/test_meshing_pipeline.py tests/test_stage_mesh.py -q` → **36 passed**.
`ruff check` on all four changed files: same finding count as `origin/main` (no new debt).

## Not done / limitations

* The product path (`apps/api/jobs.py`) does not yet enable `mesh_allow_relative_scale`; it stays opt-in until the
  surface is consumed by export and the studio viewer (Cline / Antigravity handoff).
* Mesh quality on dense clouds was not measured — the committed artifacts hold no dense cloud.
* Outlier cameras (44°, 76°, 95°) and the 7 unregistered images are untouched.
* Gauge meshes must never be exported with metre labels; exporters have not been audited for that in this change.
