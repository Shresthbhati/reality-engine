# Unresolved Capability Register

Capabilities that cannot be resolved in the current pass, with reasons, blockers, and required actions.

## 1. GPU-dependent capabilities (blocked by GPU lock)

| id | capability | blocker | required action |
|---|---|---|---|
| U-01 | Neural depth models (Depth Anything V2 Base/Large, Metric3D, Depth Pro) | GPU lock held; licence unknown (Metric3D, Depth Pro) | Release GPU lock; read weight licences; run inference tests |
| U-02 | SAM 2 on real photos | GPU lock held | Release GPU lock; run segmentation on South Building photos |
| U-03 | Grounding DINO on real photos | GPU lock held | Release GPU lock; run detection on South Building photos |
| U-04 | Gaussian splatting training/rendering | GPU lock held; non-commercial weights | Release GPU lock; run gsplat on South Building photos |
| U-05 | NeRF training (Instant-NGP) | GPU lock held | Release GPU lock; run NeRF training on South Building photos |
| U-06 | Depth ensemble (10 models) | GPU lock held | Release GPU lock; run ensemble on South Building photos |
| U-07 | Single-image mesh reconstruction (Stable Fast 3D, InstantMesh) | GPU lock held; community/non-commercial licences | Release GPU lock; read licences; run inference tests |

## 2. Licence-blocked capabilities

| id | capability | blocker | required action |
|---|---|---|---|
| L-01 | VGGT multi-view geometry | cc-by-nc-4.0 weights | Investigate independent training or commercial licence; or use VGGT-Small (apache-2.0) |
| L-02 | Depth Anything V2 Base/Large | cc-by-nc-4.0 weights | Use Small variant (apache-2.0) only; or train own model |
| L-03 | Metric3D V2 metric depth | weights host returned HTTP 401 | Read weights licence; attempt download; if blocked, design own metric depth model |
| L-04 | UniDepth V2 | weights not verified | Read weights licence; attempt download; if blocked, design own metric depth model |
| L-05 | InstantMesh | CC-BY-NC | Investigate independent training or commercial licence; or use Stable Fast 3D (community) |
| L-06 | Stable Fast 3D | Stability AI Community License | Review community licence terms; determine commercial use eligibility |
| L-07 | SAM 3D Objects | SAM License (gated) | Review gated licence terms; determine commercial use eligibility |
| L-08 | Hunyuan3D-2/2.1 | Tencent Hunyuan Community Licence (territory excludes EU/UK/South Korea) | Review territory restrictions; determine eligibility |
| L-09 | CoTracker3 | CC BY-NC 4.0 | Investigate independent training or commercial licence |
| L-10 | Depth Pro | apple-amlr research-only | Research-only; cannot be default in commercial product |
| L-11 | Marigold depth v1-1 | openrail++ (use restrictions) | Review use restrictions; or use Marigold LCM (apache-2.0) |
| L-12 | GraphDeCo 3DGS (original) | Inria/MPII custom research licence | Use gsplat (apache-2.0) instead |
| L-13 | Dust3R / MASt3R | CC BY-NC-SA 4.0 | Non-commercial; cannot be default |
| L-14 | OpenMVS / OpenSplat / ODM | AGPL-3.0 | Incompatible with commercial product; usable only as separate research tool |
| L-15 | Ultralytics YOLO | AGPL-3.0 | Incompatible with commercial product |

## 3. Ground truth blocked capabilities

| id | capability | blocker | required action |
|---|---|---|---|
| G-01 | Metric accuracy claims | 0 measured rooms | Capture and measure 6 physical rooms; run accuracy benchmark |
| G-02 | Perception metrics (mAP, precision, recall) | No annotated data | Annotate data using CVAT/Label Studio; feed Reality Benchmark |
| G-03 | Depth scale validation | No ground truth depth | Use COLMAP as reference (not independent); capture measured room for validation |
| G-04 | Material classification accuracy | No ground truth materials | Annotate materials in measured rooms; run classification benchmark |
| G-05 | Architectural topology accuracy | No ground truth topology | Annotate room layouts in measured rooms; run topology benchmark |

## 4. Hardware blocked capabilities

| id | capability | blocker | required action |
|---|---|---|---|
| H-01 | Large model inference (VGGT 1B, InstantMesh, Stable Fast 3D) | 6 GB VRAM ceiling | Quantise models; use tiled processing; implement model residency management |
| H-02 | Real-time Gaussian splatting | 6 GB VRAM ceiling | Implement CPU fallback rasteriser; use LOD; implement culling |
| H-03 | NeRF training | 6 GB VRAM ceiling | Use Instant-NGP (smaller footprint); implement tiled training; reduce batch size |
| H-04 | Full pipeline on large scenes | 16 GB RAM ceiling | Implement spatial partitioning; stream tiles; manage model residency |

## 5. Integration blocked capabilities

| id | capability | blocker | required action |
|---|---|---|---|
| I-01 | Depth ensemble in pipeline | CLI-only; not wired into pipeline | Wire ensemble.py into pipeline stage; add WorldIR recording |
| I-02 | OWLv2/ALIKED/mask2former/oneformer in production adapters | Not wired into production adapters | Wire into production adapters; add to perception pipeline |
| I-03 | WorldIR capability_toggles metadata | Not wired into WorldIR | Wire capability_toggles into WorldIR metadata; add validation |
| I-04 | Disconnected modules (admission_audit, lift_integration, plane_integration, persistence_integration, frame_validator, job_pipeline_contract) | Test-only imports; zero production consumers | Wire into production or mark as incomplete |
| I-05 | COLMAP in-process (pycolmap) | Not used in production | Evaluate in-process COLMAP; remove long-workspace-path failure class |
| I-06 | Open3D TSDF/Poisson | Not integrated | Integrate TSDF/Poisson into meshing stage; benchmark against COLMAP Poisson |
| I-07 | Open3D ICP | Not verified in production path | Verify production path usage; integrate if not used |

## 6. Research blocked capabilities

| id | capability | blocker | required action |
|---|---|---|---|
| R-01 | VGGT-style multi-view geometry | Requires trained weights (1B params) | Train own model or use VGGT-Small (apache-2.0); implement cross-view attention in Rust |
| R-02 | Inverse rendering (material reconstruction) | No licensed model available | Investigate inverse rendering without licensed model; design material reconstruction pipeline |
| R-03 | Local VLM inference | No model selected | Investigate local VLM options (licence, size, memory); design integration |
| R-04 | Procedural world generation | No implementation | Design procedural geometry, terrain, vegetation, environment pipelines |
| R-05 | Physics simulation | No implementation | Design collision, rigid body, character movement systems |
| R-06 | Large-world streaming | No implementation | Design spatial cells, LOD, culling, asynchronous loading |

## 7. Summary

Total unresolved capabilities: 34

| category | count |
|---|---|
| GPU-dependent | 7 |
| Licence-blocked | 15 |
| Ground truth blocked | 5 |
| Hardware blocked | 4 |
| Integration blocked | 7 |
| Research blocked | 6 |

**Note:** Some capabilities appear in multiple categories (e.g., VGGT is both GPU-dependent and licence-blocked). The total count reflects unique capability IDs, not category sums.