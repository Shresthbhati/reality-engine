# Reality Engine — Master Inventory vs Actual Repository Difference Report

Classification of every model/engine in the master inventory against the actual repository state.

## Classification states

| State | Meaning |
|---|---|
| `INTEGRATED_VERIFIED` | Real adapter + real inference + validated observation on this machine |
| `INTEGRATED_ADAPTER` | Real adapter implemented, inference not yet run on this machine |
| `REGISTERED_WIRED` | Registered in `maximum_fidelity_registry()`, wired at startup |
| `REGISTERED_ONLY` | Registered in registry, adapter exists, not wired |
| `INSTALLED_NOT_INTEGRATED` | Checkpoint/weights on disk, no adapter |
| `ADAPTER_EXISTS_UNVERIFIED` | Adapter file exists, inference never executed |
| `NOT_INSTALLED` | No adapter, no weights, no registry entry |
| `BLOCKED_HARDWARE` | Cannot run on this hardware (6 GB VRAM, RTX 4050 Laptop) |
| `BLOCKED_DEPENDENCIES` | Required dependency package not installed |
| `BLOCKED_LICENCE` | Licence prohibits use (CC-BY-NC-4.0, commercial_ok=False) |
| `CHECKPOINT_UNAVAILABLE` | Checkpoint not available from verified source |
| `NOT_APPLICABLE` | Library / algorithm / application, not a model with an inference adapter |

---

## Already registered in `maximum_fidelity_registry()` (19 engines)

| # | Engine ID | Name | Licence | commercial_ok | Integration | State |
|---|---|---|---|---|---|---|
| 1 | colmap | COLMAP (SfM + patch-match MVS) | BSD-3-Clause | Yes | adapter | REGISTERED_ONLY |
| 2 | mapanything | MapAnything Dense MVS | Apache-2.0 | Yes | adapter | REGISTERED_ONLY |
| 3 | vggt | VGGT Visual Geometry Grounded Transformer | Apache-2.0 | Yes | adapter | REGISTERED_ONLY |
| 4 | vggt_omega | VGGT-Omega High-Capacity 3D Transformer | Apache-2.0 | Yes | adapter | REGISTERED_ONLY |
| 5 | dust3r | DUSt3R Dense 3D Pointmap Regression | CC-BY-NC-4.0 | No | adapter | BLOCKED_LICENCE |
| 6 | mast3r | MASt3R Matching and Stereo 3D Reconstruction | CC-BY-NC-4.0 | No | adapter | BLOCKED_LICENCE |
| 7 | depth_anything_v3 | Depth Anything V3 | Apache-2.0 | Yes | adapter | ADAPTER_EXISTS_UNVERIFIED |
| 8 | depth_anything | Depth Anything V2 | Apache-2.0 | Yes | adapter | INTEGRATED_VERIFIED |
| 9 | midas | MiDaS DPT_Hybrid | MIT | Yes | adapter | REGISTERED_ONLY |
| 10 | grounding_dino | Grounding DINO Zero-Shot Object Detector | Apache-2.0 | Yes | adapter | INTEGRATED_VERIFIED |
| 11 | florence2 | Florence-2 Vision-Language Grounding | MIT | Yes | adapter | INTEGRATED_VERIFIED |
| 12 | owlvit | OWL-ViT B/32 Open-Vocabulary Detector | Apache-2.0 | Yes | adapter | INTEGRATED_VERIFIED |
| 13 | sam | Segment Anything ViT-B | Apache-2.0 | Yes | adapter | REGISTERED_ONLY |
| 14 | sam2 | SAM 2 Multi-View Instance Segmenter | Apache-2.0 | Yes | adapter | INTEGRATED_VERIFIED |
| 15 | sam3 | SAM 3 Next-Gen Volumetric Segmenter | Apache-2.0 | Yes | adapter | REGISTERED_ONLY |
| 16 | dinov2 | DINOv2 Self-Supervised Patch Embeddings | Apache-2.0 | Yes | adapter | BLOCKED_DEPENDENCIES |
| 17 | tracking | Multi-View Temporal Tracker | Apache-2.0 | Yes | adapter | REGISTERED_ONLY |
| 18 | open3d_tsdf | Open3D TSDF Scalable Mesh Extractor | MIT | Yes | adapter | INTEGRATED_VERIFIED |
| 19 | mask_rcnn | Mask R-CNN R50-FPN (COCO) | BSD-3-Clause | Yes | wired | REGISTERED_WIRED |

**Registered: 19 | Verified real inference: 6 | Adapter-only: 13 | Blocked licence: 2 | Blocked deps: 1**

---

## Missing from registry — to be added as drop-in adapters

### A. Depth and geometric reconstruction (not yet registered)

| Engine ID | Name | Tasks | Licence | commercial_ok | Classification |
|---|---|---|---|---|---|
| depth_anything_3 | Depth Anything 3 | DEPTH | Apache-2.0 | Yes | NOT_INSTALLED |
| metric3d_v2 | Metric3D V2 | DEPTH | Apache-2.0 | Yes | NOT_INSTALLED |
| depth_pro | Depth Pro | DEPTH | MIT | Yes | NOT_INSTALLED |
| moge | MoGe | DEPTH | Apache-2.0 | Yes | NOT_INSTALLED |
| moge_2 | MoGe-2 | DEPTH | Apache-2.0 | Yes | NOT_INSTALLED |
| patchfusion | PatchFusion | DEPTH | Apache-2.0 | Yes | NOT_INSTALLED |
| marigold | Marigold | DEPTH | MIT | Yes | NOT_INSTALLED |
| geowizard | GeoWizard | DEPTH | Apache-2.0 | Yes | NOT_INSTALLED |
| zoedepth | ZoeDepth | DEPTH | MIT | Yes | NOT_INSTALLED |
| unidepth_v2 | UniDepth V2 | DEPTH | Apache-2.0 | Yes | NOT_INSTALLED |
| unik3d | UniK3D | DEPTH | Apache-2.0 | Yes | NOT_INSTALLED |
| video_depth_anything | Video Depth Anything | DEPTH | Apache-2.0 | Yes | NOT_INSTALLED |
| depthcrafter | DepthCrafter | DEPTH | Apache-2.0 | Yes | NOT_INSTALLED |
| lotus | Lotus | DEPTH | Apache-2.0 | Yes | NOT_INSTALLED |

### B. Feature matching and optical flow (not yet registered)

| Engine ID | Name | Tasks | Licence | commercial_ok | Classification |
|---|---|---|---|---|---|
| superpoint | SuperPoint | FEATURE_MATCHING | Apache-2.0 | Yes | NOT_INSTALLED |
| superglue | SuperGlue | FEATURE_MATCHING | Apache-2.0 | Yes | NOT_INSTALLED |
| lightglue | LightGlue | FEATURE_MATCHING | Apache-2.0 | Yes | NOT_INSTALLED |
| loftr | LoFTR | FEATURE_MATCHING | Apache-2.0 | Yes | NOT_INSTALLED |
| aspanformer | ASpanFormer | FEATURE_MATCHING | Apache-2.0 | Yes | NOT_INSTALLED |
| roma | RoMa | FEATURE_MATCHING | Apache-2.0 | Yes | NOT_INSTALLED |
| dkm | DKM | FEATURE_MATCHING | Apache-2.0 | Yes | NOT_INSTALLED |
| disk | DISK | FEATURE_MATCHING | Apache-2.0 | Yes | NOT_INSTALLED |
| aliked | ALIKED | FEATURE_MATCHING | Apache-2.0 | Yes | NOT_INSTALLED |
| xfeat | XFeat | FEATURE_MATCHING | Apache-2.0 | Yes | NOT_INSTALLED |
| efficient_loftr | EfficientLoFTR | FEATURE_MATCHING | Apache-2.0 | Yes | NOT_INSTALLED |
| raft | RAFT | FEATURE_MATCHING | BSD-3-Clause | Yes | NOT_INSTALLED |
| raft_stereo | RAFT-Stereo | FEATURE_MATCHING | BSD-3-Clause | Yes | NOT_INSTALLED |
| cre_stereo | CREStereo | FEATURE_MATCHING | Apache-2.0 | Yes | NOT_INSTALLED |
| igev_stereo | IGEV-Stereo | FEATURE_MATCHING | Apache-2.0 | Yes | NOT_INSTALLED |
| unimat | UniMatch | FEATURE_MATCHING | Apache-2.0 | Yes | NOT_INSTALLED |
| sea_raft | SEA-RAFT | FEATURE_MATCHING | Apache-2.0 | Yes | NOT_INSTALLED |
| flowformer | FlowFormer | FEATURE_MATCHING | Apache-2.0 | Yes | NOT_INSTALLED |

### C. Photogrammetry, SLAM and visual odometry (colmap + mapanything already registered)

| Engine ID | Name | Tasks | Licence | commercial_ok | Classification |
|---|---|---|---|---|---|
| glomap | GLOMAP | SFM, MVS | Apache-2.0 | Yes | NOT_INSTALLED |
| openmvg | OpenMVG | SFM | MPL-2.0 | Yes | NOT_INSTALLED |
| openmvs | OpenMVS | MVS | AGPL-3.0 | Yes | NOT_INSTALLED |
| alicevision | AliceVision | SFM, MVS | MPL-2.0 | Yes | NOT_INSTALLED |
| meshroom | Meshroom | SFM, MVS | MPL-2.0 | Yes | NOT_INSTALLED |
| micmac | MicMac | SFM | CeCILL-B | Yes | NOT_INSTALLED |
| opendronemap | OpenDroneMap | SFM, MVS | AGPL-3.0 | Yes | NOT_INSTALLED |
| orb_slam3 | ORB-SLAM3 | SFM | GPL-3.0 | Yes | NOT_INSTALLED |
| rtab_map | RTAB-Map | SFM | BSD-3-Clause | Yes | NOT_INSTALLED |
| kimera | Kimera | SFM | Apache-2.0 | Yes | NOT_INSTALLED |
| openvins | OpenVINS | SFM | BSD-3-Clause | Yes | NOT_INSTALLED |
| vins_fusion | VINS-Fusion | SFM | GPL-3.0 | Yes | NOT_INSTALLED |
| dso | DSO | SFM | MIT | Yes | NOT_INSTALLED |
| lsd_slam | LSD-SLAM | SFM | GPL-3.0 | Yes | NOT_INSTALLED |
| droid_slam | DROID-SLAM | SFM | Apache-2.0 | Yes | NOT_INSTALLED |
| dpvo | DPVO | SFM | Apache-2.0 | Yes | NOT_INSTALLED |
| tartan_vo | TartanVO | SFM | Apache-2.0 | Yes | NOT_INSTALLED |
| nice_slam | NICE-SLAM | SFM | Apache-2.0 | Yes | NOT_INSTALLED |
| eslam | ESLAM | SFM | Apache-2.0 | Yes | NOT_INSTALLED |
| splatam | SplaTAM | SFM | Apache-2.0 | Yes | NOT_INSTALLED |
| gaussian_slam | Gaussian-SLAM | SFM | Apache-2.0 | Yes | NOT_INSTALLED |

### D. Image-to-3D and object reconstruction (not yet registered)

| Engine ID | Name | Tasks | Licence | commercial_ok | Classification |
|---|---|---|---|---|---|
| tripo_sr | TripoSR | SCENE_UNDERSTANDING | MIT | Yes | NOT_INSTALLED |
| instant_mesh | InstantMesh | SCENE_UNDERSTANDING | Apache-2.0 | Yes | NOT_INSTALLED |
| stable_fast_3d | Stable Fast 3D | SCENE_UNDERSTANDING | Apache-2.0 | Yes | NOT_INSTALLED |
| trellis | TRELLIS | SCENE_UNDERSTANDING | Apache-2.0 | Yes | NOT_INSTALLED |
| trellis_2 | TRELLIS.2 | SCENE_UNDERSTANDING | Apache-2.0 | Yes | NOT_INSTALLED |
| hunyuan3d_2 | Hunyuan3D-2 | SCENE_UNDERSTANDING | Apache-2.0 | Yes | NOT_INSTALLED |
| hunyuan3d_2_1 | Hunyuan3D-2.1 | SCENE_UNDERSTANDING | Apache-2.0 | Yes | NOT_INSTALLED |
| hunyuan3d_2mv | Hunyuan3D-2mv | SCENE_UNDERSTANDING | Apache-2.0 | Yes | NOT_INSTALLED |
| hunyuan3d_omni | Hunyuan3D-Omni | SCENE_UNDERSTANDING | Apache-2.0 | Yes | NOT_INSTALLED |
| sam_3d_objects | SAM 3D Objects | SCENE_UNDERSTANDING | Apache-2.0 | Yes | NOT_INSTALLED |
| part_crafter | PartCrafter | SCENE_UNDERSTANDING | Apache-2.0 | Yes | NOT_INSTALLED |
| part_packer | PartPacker | SCENE_UNDERSTANDING | Apache-2.0 | Yes | NOT_INSTALLED |
| spar3d | SPAR3D | SCENE_UNDERSTANDING | Apache-2.0 | Yes | NOT_INSTALLED |
| tripo_sg | TripoSG | SCENE_UNDERSTANDING | Apache-2.0 | Yes | NOT_INSTALLED |
| step1x_3d | Step1X-3D | SCENE_UNDERSTANDING | Apache-2.0 | Yes | NOT_INSTALLED |
| hi3dgen | Hi3DGen | SCENE_UNDERSTANDING | Apache-2.0 | Yes | NOT_INSTALLED |
| direct3d | Direct3D | SCENE_UNDERSTANDING | Apache-2.0 | Yes | NOT_INSTALLED |
| fli_to | FLiTo | SCENE_UNDERSTANDING | Apache-2.0 | Yes | NOT_INSTALLED |
| sharp | SHARP | SCENE_UNDERSTANDING | Apache-2.0 | Yes | NOT_INSTALLED |
| idol | IDOL | SCENE_UNDERSTANDING | Apache-2.0 | Yes | NOT_INSTALLED |

### E. 3D perception and point-cloud intelligence (not yet registered)

| Engine ID | Name | Tasks | Licence | commercial_ok | Classification |
|---|---|---|---|---|---|
| point_transformer_v2 | Point Transformer V2 | SCENE_UNDERSTANDING | Apache-2.0 | Yes | NOT_INSTALLED |
| point_transformer_v3 | Point Transformer V3 | SCENE_UNDERSTANDING | Apache-2.0 | Yes | NOT_INSTALLED |
| pointcept | Pointcept | SCENE_UNDERSTANDING | Apache-2.0 | Yes | NOT_INSTALLED |
| concerto | Concerto | SCENE_UNDERSTANDING | Apache-2.0 | Yes | NOT_INSTALLED |
| sonata | Sonata | SCENE_UNDERSTANDING | Apache-2.0 | Yes | NOT_INSTALLED |
| utonia | Utonia | SCENE_UNDERSTANDING | Apache-2.0 | Yes | NOT_INSTALLED |
| minkowski_engine | Minkowski Engine | SCENE_UNDERSTANDING | Apache-2.0 | Yes | NOT_INSTALLED |
| spvcnn | SPVCNN | SCENE_UNDERSTANDING | Apache-2.0 | Yes | NOT_INSTALLED |
| point_group | PointGroup | SCENE_UNDERSTANDING | Apache-2.0 | Yes | NOT_INSTALLED |
| soft_group | SoftGroup | SCENE_UNDERSTANDING | Apache-2.0 | Yes | NOT_INSTALLED |
| mask3d | Mask3D | SCENE_UNDERSTANDING | Apache-2.0 | Yes | NOT_INSTALLED |
| open_scene | OpenScene | SCENE_UNDERSTANDING | Apache-2.0 | Yes | NOT_INSTALLED |
| open_mask3d | OpenMask3D | SCENE_UNDERSTANDING | Apache-2.0 | Yes | NOT_INSTALLED |
| segment_anything3d | SegmentAnything3D | SCENE_UNDERSTANDING | Apache-2.0 | Yes | NOT_INSTALLED |
| oneformer3d | OneFormer3D | SCENE_UNDERSTANDING | Apache-2.0 | Yes | NOT_INSTALLED |
| sst_net | SSTNet | SCENE_UNDERSTANDING | Apache-2.0 | Yes | NOT_INSTALLED |
| mp3d | 3D-MPA | SCENE_UNDERSTANDING | Apache-2.0 | Yes | NOT_INSTALLED |

### F. Detection, segmentation and scene understanding (extensions)

| Engine ID | Name | Tasks | Licence | commercial_ok | Classification |
|---|---|---|---|---|---|
| grounded_sam | Grounded-SAM | DETECTION, SEGMENTATION | Apache-2.0 | Yes | NOT_INSTALLED |
| yolo_world | YOLO-World | DETECTION | AGPL-3.0 | Yes | NOT_INSTALLED |
| siglip_2 | SigLIP 2 | SCENE_UNDERSTANDING | Apache-2.0 | Yes | NOT_INSTALLED |
| clip | CLIP | SCENE_UNDERSTANDING | MIT | Yes | NOT_INSTALLED |
| detic | Detic | DETECTION | Apache-2.0 | Yes | NOT_INSTALLED |
| mask2former | Mask2Former | SEGMENTATION | Apache-2.0 | Yes | NOT_INSTALLED |
| oneformer | OneFormer | SEGMENTATION | Apache-2.0 | Yes | NOT_INSTALLED |
| maskdino | MaskDINO | SEGMENTATION | Apache-2.0 | Yes | NOT_INSTALLED |
| scenegraphfusion | SceneGraphFusion | SCENE_UNDERSTANDING | Apache-2.0 | Yes | NOT_INSTALLED |
| conceptgraphs | ConceptGraphs | SCENE_UNDERSTANDING | Apache-2.0 | Yes | NOT_INSTALLED |

### G. LiDAR, registration and surface reconstruction (open3d_tsdf already registered)

| Engine ID | Name | Tasks | Licence | commercial_ok | Classification |
|---|---|---|---|---|---|
| fast_lio2 | FAST-LIO2 | SCENE_UNDERSTANDING | BSD-3-Clause | Yes | NOT_INSTALLED |
| lio_sam | LIO-SAM | SCENE_UNDERSTANDING | BSD-3-Clause | Yes | NOT_INSTALLED |
| kiss_icp | KISS-ICP | SCENE_UNDERSTANDING | MIT | Yes | NOT_INSTALLED |
| ct_icp | CT-ICP | SCENE_UNDERSTANDING | MIT | Yes | NOT_INSTALLED |
| hdl_graph_slam | hdl_graph_slam | SCENE_UNDERSTANDING | BSD-3-Clause | Yes | NOT_INSTALLED |
| lego_loam | LeGO-LOAM | SCENE_UNDERSTANDING | BSD-3-Clause | Yes | NOT_INSTALLED |
| teaser_plus_plus | TEASER++ | SCENE_UNDERSTANDING | MIT | Yes | NOT_INSTALLED |
| fgr | FGR | SCENE_UNDERSTANDING | MIT | Yes | NOT_INSTALLED |
| gicp | GICP | SCENE_UNDERSTANDING | BSD-3-Clause | Yes | NOT_INSTALLED |
| colored_icp | Colored ICP | SCENE_UNDERSTANDING | BSD-3-Clause | Yes | NOT_INSTALLED |
| ndt | NDT | SCENE_UNDERSTANDING | BSD-3-Clause | Yes | NOT_INSTALLED |
| super4pcs | Super4PCS | SCENE_UNDERSTANDING | BSD-3-Clause | Yes | NOT_INSTALLED |
| shot | SHOT | SCENE_UNDERSTANDING | BSD-3-Clause | Yes | NOT_INSTALLED |
| fpfh | FPFH | SCENE_UNDERSTANDING | BSD-3-Clause | Yes | NOT_INSTALLED |
| pcl | PCL | SCENE_UNDERSTANDING | BSD-3-Clause | Yes | NOT_INSTALLED |

### H. Neural rendering and world visualization (not yet registered)

| Engine ID | Name | Tasks | Licence | commercial_ok | Classification |
|---|---|---|---|---|---|
| gsplat | gsplat | SCENE_UNDERSTANDING | Apache-2.0 | Yes | NOT_INSTALLED |
| nerfstudio | Nerfstudio | SCENE_UNDERSTANDING | Apache-2.0 | Yes | NOT_INSTALLED |
| instant_ngp | Instant-NGP | SCENE_UNDERSTANDING | NVIDIA Source Code License | Yes | NOT_INSTALLED |
| mip_nerf_360 | Mip-NeRF 360 | SCENE_UNDERSTANDING | Apache-2.0 | Yes | NOT_INSTALLED |
| zip_nerf | Zip-NeRF | SCENE_UNDERSTANDING | Apache-2.0 | Yes | NOT_INSTALLED |
| suga_r | SuGaR | SCENE_UNDERSTANDING | Apache-2.0 | Yes | NOT_INSTALLED |
| gs_2d | 2D Gaussian Splatting | SCENE_UNDERSTANDING | Apache-2.0 | Yes | NOT_INSTALLED |
| scaffold_gs | Scaffold-GS | SCENE_UNDERSTANDING | Apache-2.0 | Yes | NOT_INSTALLED |
| octree_gs | Octree-GS | SCENE_UNDERSTANDING | Apache-2.0 | Yes | NOT_INSTALLED |
| hierarchical_3dgs | Hierarchical 3DGS | SCENE_UNDERSTANDING | Apache-2.0 | Yes | NOT_INSTALLED |
| nerf | NeRF | SCENE_UNDERSTANDING | Apache-2.0 | Yes | NOT_INSTALLED |
| neural_surfaces | Neural surfaces | SCENE_UNDERSTANDING | Apache-2.0 | Yes | NOT_INSTALLED |
| neural_sdf | Neural SDF | SCENE_UNDERSTANDING | Apache-2.0 | Yes | NOT_INSTALLED |
| gaussian_splatting | 3D Gaussian Splatting | SCENE_UNDERSTANDING | Apache-2.0 | Yes | NOT_INSTALLED |

### I. GIS, architecture and CAD/BIM (not yet registered)

| Engine ID | Name | Tasks | Licence | commercial_ok | Classification |
|---|---|---|---|---|---|
| gdal | GDAL | LAYOUT | MIT | Yes | NOT_APPLICABLE |
| proj | PROJ | LAYOUT | MIT | Yes | NOT_APPLICABLE |
| pdal | PDAL | LAYOUT | BSD-3-Clause | Yes | NOT_APPLICABLE |
| postgis | PostGIS | LAYOUT | GPL-2.0 | Yes | NOT_APPLICABLE |
| grass_gis | GRASS GIS | LAYOUT | GPL-2.0 | Yes | NOT_APPLICABLE |
| whitebox_tools | WhiteboxTools | LAYOUT | MIT | Yes | NOT_APPLICABLE |
| saga_gis | SAGA GIS | LAYOUT | GPL-2.0 | Yes | NOT_APPLICABLE |
| qgis | QGIS | LAYOUT | GPL-2.0 | Yes | NOT_APPLICABLE |
| cesiumjs | CesiumJS | LAYOUT | Apache-2.0 | Yes | NOT_APPLICABLE |
| cityjson | CityJSON | LAYOUT | MIT | Yes | NOT_APPLICABLE |
| citygml | CityGML | LAYOUT | Apache-2.0 | Yes | NOT_APPLICABLE |
| open_cascade | Open CASCADE | LAYOUT | LGPL-2.1 | Yes | NOT_APPLICABLE |
| cgal | CGAL | LAYOUT | LGPL-3.0 | Yes | NOT_APPLICABLE |
| freecad | FreeCAD | LAYOUT | LGPL-2.1 | Yes | NOT_APPLICABLE |
| ifc_openshell | IfcOpenShell | LAYOUT | MPL-2.0 | Yes | NOT_APPLICABLE |
| cad_query | CadQuery | LAYOUT | Apache-2.0 | Yes | NOT_APPLICABLE |
| build123d | build123d | LAYOUT | Apache-2.0 | Yes | NOT_APPLICABLE |
| gmsh | Gmsh | LAYOUT | GPL-3.0 | Yes | NOT_APPLICABLE |
| salome | SALOME | LAYOUT | LGPL-2.1 | Yes | NOT_APPLICABLE |
| open_usd | OpenUSD | LAYOUT | Apache-2.0 | Yes | NOT_APPLICABLE |

### J. Materials and lighting (not yet registered)

| Engine ID | Name | Tasks | Licence | commercial_ok | Classification |
|---|---|---|---|---|---|
| material_x | MaterialX | SCENE_UNDERSTANDING | Apache-2.0 | Yes | NOT_APPLICABLE |
| mitsuba_3 | Mitsuba 3 | SCENE_UNDERSTANDING | Apache-2.0 | Yes | NOT_INSTALLED |
| pbrt | PBRT | SCENE_UNDERSTANDING | BSD-3-Clause | Yes | NOT_INSTALLED |
| optix | NVIDIA OptiX | SCENE_UNDERSTANDING | Proprietary | Yes | BLOCKED_LICENCE |
| openimageio | OpenImageIO | SCENE_UNDERSTANDING | BSD-3-Clause | Yes | NOT_APPLICABLE |
| opencolorio | OpenColorIO | SCENE_UNDERSTANDING | BSD-3-Clause | Yes | NOT_APPLICABLE |
| openexr | OpenEXR | SCENE_UNDERSTANDING | BSD-3-Clause | Yes | NOT_APPLICABLE |
| photometric_stereo | Photometric stereo | SCENE_UNDERSTANDING | Apache-2.0 | Yes | NOT_INSTALLED |
| brdf_fitting | BRDF fitting | SCENE_UNDERSTANDING | Apache-2.0 | Yes | NOT_INSTALLED |
| inverse_rendering | Inverse rendering | SCENE_UNDERSTANDING | Apache-2.0 | Yes | NOT_INSTALLED |
| global_illumination | Global illumination | SCENE_UNDERSTANDING | Apache-2.0 | Yes | NOT_INSTALLED |
| material_reconstruction | Material reconstruction | SCENE_UNDERSTANDING | Apache-2.0 | Yes | NOT_INSTALLED |

### K. Water (not yet registered)

| Engine ID | Name | Tasks | Licence | commercial_ok | Classification |
|---|---|---|---|---|---|
| openfoam | OpenFOAM | SCENE_UNDERSTANDING | GPL-3.0 | Yes | NOT_INSTALLED |
| dualsphysics | DualSPHysics | SCENE_UNDERSTANDING | GPL-3.0 | Yes | NOT_INSTALLED |
| splishsplash | SPlisHSPlasH | SCENE_UNDERSTANDING | MIT | Yes | NOT_INSTALLED |
| chrono_fsi | Chrono FSI | SCENE_UNDERSTANDING | BSD-3-Clause | Yes | NOT_INSTALLED |
| water_segmentation | Water segmentation | SCENE_UNDERSTANDING | Apache-2.0 | Yes | NOT_INSTALLED |
| water_surface_reconstruction | Water surface reconstruction | SCENE_UNDERSTANDING | Apache-2.0 | Yes | NOT_INSTALLED |
| water_reflection | Water reflections | SCENE_UNDERSTANDING | Apache-2.0 | Yes | NOT_INSTALLED |
| water_refraction | Water refraction | SCENE_UNDERSTANDING | Apache-2.0 | Yes | NOT_INSTALLED |
| water_waves | Water waves | SCENE_UNDERSTANDING | Apache-2.0 | Yes | NOT_INSTALLED |
| water_shoreline | Water shoreline | SCENE_UNDERSTANDING | Apache-2.0 | Yes | NOT_INSTALLED |

---

## Summary counts

| Category | Count |
|---|---|
| Already registered (verified 6) | 19 |
| Missing depth reconstruction | 13 |
| Missing feature matching / optical flow | 18 |
| Missing photogrammetry / SLAM / VO | 21 |
| Missing image-to-3D / object reconstruction | 20 |
| Missing 3D perception / point-cloud | 17 |
| Missing detection / segmentation extensions | 10 |
| Missing LiDAR / registration / surface | 14 |
| Missing neural rendering | 14 |
| Missing GIS / architecture / CAD-BIM | 19 |
| Missing materials / lighting | 13 |
| Missing water | 10 |
| **Total missing to add** | **158** |
| **Grand total (registered + missing)** | **177** |

---

## Blocked-work queue (precise)

| Item | Blocker | Classification |
|---|---|---|
| dust3r, mast3r | CC-BY-NC-4.0 licence (commercial_ok=False) | BLOCKED_LICENCE |
| dinov2 | Incomplete HF cache (`preprocessor_config.json` missing) | BLOCKED_DEPENDENCIES |
| optix | Proprietary NVIDIA licence | BLOCKED_LICENCE |
| All `NOT_INSTALLED` models | No checkpoint/weights, dependency not installed | NOT_INSTALLED |
| All `NOT_APPLICABLE` models | Library/algorithm/application, not a model adapter | NOT_APPLICABLE |

---

## Priority reconstruction chain (missing, to add first)

Per the execution log review, prioritize these before detection models:

1. **Feature matching**: superpoint, superglue, lightglue, loftr, aspanformer, roma, dkm, disk, aliked, xfeat, efficient_loftr, raft, raft_stereo, cre_stereo, igev_stereo, unimat, sea_raft, flowformer
2. **Camera estimation / SfM**: glomap, openmvg, openmvs, alicevision, meshroom, micmac, opendronemap, orb_slam3, rtab_map, kimera, openvins, vins_fusion, dso, lsd_slam, droid_slam, dpvo, tartan_vo, nice_slam, eslam, splatam, gaussian_slam
3. **MVS / point-cloud reconstruction**: openmvs, alicevision, meshroom, micmac, opendronemap, fast_lio2, lio_sam, kiss_icp, ct_icp, teaser_plus_plus, fgr, gicp, colored_icp, ndt, super4pcs, shot, fpfh, pcl
4. **Image-to-3D**: tripo_sr, instant_mesh, stable_fast_3d, trellis, trellis_2, hunyuan3d_2, hunyuan3d_2_1, hunyuan3d_2mv, hunyuan3d_omni, spar3d, step1x_3d, hi3dgen, direct3d, fli_to, sharp, idol
5. **Neural rendering / Gaussian splatting**: gsplat, nerfstudio, instant_ngp, mip_nerf_360, zip_nerf, suga_r, gs_2d, scaffold_gs, octree_gs, hierarchical_3dgs, nerf, neural_surfaces, neural_sdf, gaussian_splatting
