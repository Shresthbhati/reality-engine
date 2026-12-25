# Engine registry

Technologies discussed for Reality Engine. Listing one is not a decision to integrate it.

- **Code mentions**: source files outside docs and tests whose text matches the name. A mention can be a comment or a stub; it does not show the thing works.
- **Licence**: from general knowledge, **not verified** against each repository. Check code and weights separately before use. `check` = read the terms first; `non-commercial` = do not ship.
- Still to record before adopting an entry: repository, hardware, inputs and outputs, benchmark, failure modes.

## Photogrammetry and reconstruction

| Name | Licence | Code mentions |
|---|---|---|
| COLMAP | permissive: BSD | 158, e.g. `apps/api/auth.py` |
| AliceVision | permissive: MPL-2.0 | 4, e.g. `engine/technologies/catalog.py` |
| Meshroom | permissive: MPL-2.0 | 4, e.g. `engine/technologies/catalog.py` |
| OpenMVG | permissive: MPL-2.0 | 4, e.g. `engine/multiengine/catalogue.py` |
| OpenMVS | check: AGPL-3.0 | 4, e.g. `engine/multiengine/catalogue.py` |
| OpenDroneMap (ODM) | check: AGPL-3.0 | 4, e.g. `engine/technologies/catalog.py` |

## Neural rendering and Gaussian splatting

| Name | Licence | Code mentions |
|---|---|---|
| NeRF | check: method; depends on implementation | 1, e.g. `scripts/build_open_source_registry.py` |
| Nerfstudio | permissive: Apache-2.0 | 4, e.g. `benchmarks/datasets/adapters.py` |
| 3D Gaussian Splatting (3DGS) | non-commercial: original Inria code; reimplementations differ | 12, e.g. `apps/api/routes_splats.py` |
| gsplat | permissive: Apache-2.0 | 3, e.g. `engine/multiengine/catalogue.py` |
| Mip-Splatting | non-commercial: derived from Inria code | none |

## Image-to-3D

| Name | Licence | Code mentions |
|---|---|---|
| TRELLIS.2 | check: MIT claimed; dependencies differ | none |
| Hunyuan3D 2.1 | check: Tencent community licence, region limits | none |
| SAM 3D Objects | check: Meta SAM licence | none |
| Pixel3D | check: exact project not identified | none |
| PartPacker | check: NVIDIA licence | none |
| Stable Fast 3D | check: Stability community licence | none |
| TripoSR | permissive: MIT | none |

## Scene generation

| Name | Licence | Code mentions |
|---|---|---|
| HunyuanWorld 1.0 | check: Tencent community licence, region limits | none |

## Rigging and motion

| Name | Licence | Code mentions |
|---|---|---|
| UniRig | check: check weights | none |
| Puppeteer (3D rigging) | check: exact project not identified | none |
| HY-Motion 1.0 | check: Tencent community licence | none |

## Vision, segmentation, depth, matching

| Name | Licence | Code mentions |
|---|---|---|
| SAM | permissive: Apache-2.0 | 15, e.g. `benchmarks/perception/verify_models_sprint10.py` |
| SAM 2 | permissive: Apache-2.0 | 34, e.g. `engine/hardware/weight_licenses.py` |
| SAM 3 | check: Meta SAM licence | 8, e.g. `engine/hardware/weight_licenses.py` |
| Grounding DINO | permissive: Apache-2.0 | 67, e.g. `benchmarks/hardware/pc_resource_benchmark.py` |
| YOLO | check: Ultralytics versions are AGPL-3.0 | 12, e.g. `apps/cli/main.py` |
| Detectron2 | permissive: Apache-2.0 | 5, e.g. `engine/multiengine/catalogue.py` |
| Mask2Former | check: code MIT; check weights | 4, e.g. `engine/multiengine/catalogue.py` |
| Depth Anything | check: V2 Small Apache; larger V2 non-commercial; metric-indoor entry is undeclared | 46, e.g. `benchmarks/hardware/measure_sequential_execution.py` |
| Metric3D | check: BSD code; check weights | 16, e.g. `apps/api/evidence_world_stage.py` |
| ZoeDepth | permissive: MIT | 3, e.g. `engine/multiengine/catalogue.py` |
| MiDaS | permissive: MIT | 37, e.g. `benchmarks/hardware/measure_sequential_execution.py` |
| DINOv2 | permissive: Apache-2.0 | 30, e.g. `engine/hardware/weight_licenses.py` |
| CLIP | permissive: MIT | 1, e.g. `perception/intelligence/clip_semantic.py` |
| SigLIP | permissive: Apache-2.0 | 3, e.g. `perception/intelligence/clip_semantic.py` |
| SuperPoint | non-commercial: original weights | 2, e.g. `engine/multiengine/catalogue.py` |
| SuperGlue | non-commercial: original weights | 1, e.g. `engine/multiengine/catalogue.py` |
| LightGlue | permissive: Apache-2.0; depends on features used | 25, e.g. `.benchmarks/matcher_benchmark.py` |
| RAFT | permissive: BSD | none |
| DUSt3R | non-commercial: CC BY-NC-SA | 9, e.g. `engine/hardware/weight_licenses.py` |
| MASt3R | non-commercial: CC BY-NC-SA | 16, e.g. `engine/hardware/weight_licenses.py` |
| VGGT | non-commercial: default weights; a separate commercial checkpoint exists | 8, e.g. `engine/hardware/weight_licenses.py` |

## Geometry and point clouds

| Name | Licence | Code mentions |
|---|---|---|
| Open3D | permissive: MIT | 24, e.g. `benchmarks/__init__.py` |
| Point Cloud Library (PCL) | permissive: BSD | none |
| PDAL | permissive: BSD | 2, e.g. `engine/technologies/adapters.py` |
| MeshLab | check: GPL | none |
| PyMeshLab | check: GPL | none |
| CGAL | check: GPL/LGPL or commercial | 3, e.g. `engine/multiengine/catalogue.py` |
| Trimesh | permissive: MIT | 13, e.g. `benchmarks/datasets/run_benchmark.py` |
| Blender | check: GPL; run as a separate program | 28, e.g. `apps/api/export_openapi.py` |

## GIS and mapping

| Name | Licence | Code mentions |
|---|---|---|
| OpenStreetMap (OSM) | check: ODbL data, attribution required | 18, e.g. `apps/api/routes_geo.py` |
| Overpass API | check: service usage limits | 6, e.g. `apps/api/routes_geo.py` |
| Pyrosm | permissive: MIT | none |
| osm2pgsql | check: GPL | none |
| OSM2World | check: LGPL | none |
| PostGIS | check: GPL | 3, e.g. `apps/api/db.py` |
| GDAL | permissive: MIT | 6, e.g. `engine/technologies/adapters.py` |
| PROJ | permissive: MIT | 9, e.g. `apps/api/routes_places.py` |
| QGIS | check: GPL | 2, e.g. `scripts/build_open_source_registry.py` |
| MapLibre | permissive: BSD | 8, e.g. `frontend/eslint.config.mjs` |
| CesiumJS | permissive: Apache-2.0 | 1, e.g. `exporters/tiles3d/exporter.py` |
| OpenLayers | permissive: BSD | none |
| Leaflet | permissive: BSD | none |
| 3D Tiles | permissive: open standard | 3, e.g. `exporters/profiles.py` |

## Terrain and imagery data

| Name | Licence | Code mentions |
|---|---|---|
| Copernicus DEM | check: free, attribution terms | none |
| NASADEM | permissive: public data | none |
| SRTM | permissive: public data | none |
| USGS elevation data | permissive: public data | none |
| OpenAerialMap | check: per-image CC licence | none |
| Mapillary | check: CC BY-SA imagery, API terms | none |
| KartaView | check: CC BY-SA imagery | none |

## Routing

| Name | Licence | Code mentions |
|---|---|---|
| OSRM | permissive: BSD | none |
| Valhalla | permissive: MIT | none |
| GraphHopper | permissive: Apache-2.0 | none |
| GPSBabel | check: GPL | none |
| GPX | permissive: open format | 3, e.g. `apps/api/routes_misc.py` |

## CAD and BIM

| Name | Licence | Code mentions |
|---|---|---|
| IFC | permissive: open standard | 28, e.g. `apps/api/billing_service.py` |
| IfcOpenShell | check: LGPL | 12, e.g. `apps/api/routes_export.py` |
| BlenderBIM / Bonsai | check: GPL | none |
| Revit | check: commercial product | 2, e.g. `apps/api/billing_service.py` |
| FreeCAD | check: LGPL | none |
| Open CASCADE | check: LGPL | 1, e.g. `engine/technologies/catalog.py` |
| DXF | permissive: format | 13, e.g. `apps/api/billing_service.py` |
| CityGML | permissive: open standard | 14, e.g. `apps/api/routes_export.py` |
| CityJSON | permissive: open standard | 19, e.g. `apps/api/billing_service.py` |

## Rendering and frameworks

| Name | Licence | Code mentions |
|---|---|---|
| Three.js | permissive: MIT | 7, e.g. `apps/studio/src/viewer/scene3d.ts` |
| WebGL | permissive: web standard | 11, e.g. `apps/studio/src/viewer/scene3d.ts` |
| WebGPU | permissive: web standard | 1, e.g. `apps/viewer/vendor/three.module.min.js` |
| GLSL | permissive: language | 2, e.g. `apps/viewer/vendor/three.module.min.js` |
| WGSL | permissive: language | none |
| glTF | permissive: open standard | 56, e.g. `apps/api/billing_service.py` |
| OpenUSD | permissive: modified Apache-2.0 | 18, e.g. `apps/api/billing_service.py` |
| Blender Geometry Nodes | check: part of Blender (GPL) | none |
| Blender Python API | check: part of Blender (GPL) | 1, e.g. `exporters/blender/exporter.py` |

## Methods (techniques, not engines)

- **Geometry and mathematics:** Euclidean geometry, analytic geometry, linear algebra, trigonometry, vector calculus, differential geometry, computational geometry, computational topology, Bezier curves, B-splines, NURBS, parametric modelling, boolean geometry, sweep and loft modelling, subdivision surfaces, numerical optimisation, least-squares estimation, bundle adjustment.
- **Physical simulation:** FEM, CFD, fluid simulation, rigid-body dynamics, collision detection, cloth simulation, particle simulation.
- **Rendering and material models:** PBR, Lambertian diffuse, Phong / Blinn-Phong, Cook-Torrance, GGX microfacet BRDF, Fresnel reflection, subsurface scattering, volumetric rendering, screen-space reflections, ray tracing, path tracing, global illumination, image-based lighting.

## Research still needed

indoor mapping and room-scale reconstruction; architectural feature and structural element classification; BIM-to-photogrammetry alignment; material recognition and estimation; procedural architectural generation; large-scale 3D scene understanding; physics and fluid simulation; change detection and temporal reconstruction; uncertainty estimation and multi-sensor fusion; semantic world graphs and spatial reasoning.
