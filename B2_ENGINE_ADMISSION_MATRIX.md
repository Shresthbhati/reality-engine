# B2 Engine Admission Matrix

Date: 2026-12-29
Branch: feat/studio-visual-intelligence

Rule: every engine is evaluated independently before ensemble admission. An
ensemble must beat a strong single baseline on held-out points. Where an
engine's output unit, confidence or availability is not measured, it is marked
unverified, not assumed.

Legend: COLMAP-SfM = multi-view geometry (CPU+GPU); depth providers and
detection/segmentation providers carry their recorded metadata. "Prod stage"
is the production stage that would consume it; A2 owns contracts.

## 1. Multi-view geometry (baseline engine)

| Engine | Input | Output | Frame / units | Confidence | Failure conditions | Runtime | Licence | Prod integration |
|---|---|---|---|---|---|---|---|---|
| COLMAP SfM backend | registered photos | camera poses + sparse points | SfM gauge (COLMAP_SFM_UNITS), no metric scale | reprojection residual is self-consistency, not accuracy | weak baseline, low overlap, <30 observations/camera, degenerate (coincident/collinear/coplanar) centres | GPU-bound run; diagnostics CPU-only | BSD (COLMAP) | production (`engine/pipeline`, `apps/api/jobs.py`) |

Measured South Building baseline (historical): 32/32 registered, 49,608 points,
median residual ~0.433 px. `test_camera_degeneracy.py` asserts this and passes
on CPU.

## 2. Depth providers (`engine/multiengine/depth_providers.py`)

| Provider | Unit convention | Scale anchor required | Admission state | Blocker | Licence / commercial | VRAM | Production call |
|---|---|---|---|---|---|---|---|
| depth_anything_v2_small | relative | yes | benchmark_relative_only | relative only; not metric | pinned, unverified for metric | metadata | not production metric |
| midas_dpt_hybrid | relative | yes | registered (relative benchmark only) | relative only | — | metadata | relative benchmark only |
| depth_pro | metric | no | registered | licence_unverified | licence unverified | metadata | not admitted to metric |
| zoedepth | metric | no | blocked | weights not on disk | — | metadata | none |
| unidepth_v2 | metric | no | blocked | weights not on disk | — | metadata | none |
| depth_anything_v3_small | relative | yes | blocked | weights not cached / licence unread | — | metadata | none |
| HeuristicDepthPriorBackend | relative | — | unit fixed to "relative" (was wrongly "meters") | uncalibrated | code | CPU | relative fallback |
| DepthAnythingV2Backend | relative / inverse_depth | — | uncalibrated | — | model | GPU | via depth stage |
| DepthAnythingV2MetricBackend | meters, `metric_estimated` | — | never promoted to calibrated metric | uncalibrated confidence 0.65 | model | GPU | not metric |
| DepthProBackend (capability_evidence_contract) | metric | — | IMPLEMENTED_UNVERIFIED | smoke run only, no held-out accuracy | model | GPU | not admitted metric |

Depth provider admission cheques: unverified licence, non-commercial, VRAM
over ceiling (5200 MB usable on the 6 GB GPU), relative output requiring a
measured anchor. None of the metric providers is admitted to production metric
scale.

## 3. Detection / segmentation providers (`perception/detection/provider_admission.py`)

| Provider | Task | Integration | Admission stage | Blocker | VRAM (source) | Commercial |
|---|---|---|---|---|---|---|
| grounding_dino_tiny | open-vocab detection | adapter | LICENCE VERIFIED | weights not on disk; GPU locked | 2500 MB (planning estimate) | yes |
| florence2_base | detection/caption | adapter | LICENCE VERIFIED | weights not on disk; GPU locked | 631 MB (measured) | yes |
| owlv2_base | open-vocab detection | registry-only | LICENCE VERIFIED | weights not on disk; GPU locked; not wired into production adapter | 3000 MB (planning estimate) | yes |
| sam_vit_b | segmentation | adapter | LICENCE VERIFIED | weights not on disk; GPU locked | 950 MB (measured) | yes |
| sam2_1_hiera_small | segmentation/tracking | wired | LICENCE VERIFIED | weights not on disk; GPU locked | 1670 MB (measured) | yes |

No detection/segmentation provider is PRODUCTION APPROVED. Every record has a
blocker. Unavailable providers raise (`DetectorUnavailable` /
`ProviderUnavailable`); no silent fallback.

## 4. Geometric and semantic engines (B1 capabilities, CPU)

| Capability | Module | Output / unit | Provenance / confidence | Refusal condition | Prod consumer (to agree with A2) |
|---|---|---|---|---|---|
| Registration diagnostics | `reconstruction/registration_diagnostics.py` | per-photo residuals, status, covisibility groups, degeneracy | measured; no confidence claim | residual unavailable for unsupported camera model | diagnostics only; `measure`/`camera_degeneracy` have unit-test callers; production wiring to verify |
| Depth-scale readiness | `reconstruction/scale/depth_scale_readiness.py` | per-view alignable/refused, reasons | `confidence=None` when unmeasured | <15 co-observed points, baseline angle outside [5,75]°, no pair | pre-lifting gate |
| Metric anchor validation | `engine/multiengine/depth_scale_alignment.py` | `ScaleAlignmentResult`, scale_state | METRIC only with surveyed anchor | forged provenance, bad units, poor held-out fit | metric export gate |
| Depth ensemble | `engine/multiengine/ensemble.py` | per-photo errors, fused map, disagreement | held-out error | not called better unless beats best single | benchmark only; not in job (P0-02) |
| Depth fusion | `engine/multiengine/depth_fusion.py` | TSDF mesh, per-component view provenance | gauge units `SFM_GAUGE` | contradictory view rejected | fuse stage of depth coverage (CLI/benchmark; wiring pending) |
| Plane detection | `reconstruction/plane_detection.py` | planes, room dims in `sfm_gauge` | ESTIMATED, `confidence=None` | <8 inlier faces, no valid consensus | architectural structure stage (candidate; not adopted) |
| Semantic lifting | `reconstruction/lifting/scale_safety.py` | liftable/refused views | `confidence=None` | undeclared scale, underconstrained | lifting stage |
| Identity/association | `perception/instances/association_validator.py` | verdicts, risks, uncertainty | OBSERVED/RECONSTRUCTED/INFERRED/CONFLICT | same-image, appearance-only | `perception/multi_engine_stage.py` (fusion facts) |
| Frame chain | `reconstruction/multiscale/frame_chain.py` | composed Sim(3), drift | drift only on anchored links | cycle, multiple parents | multi-scale registration (not yet in lifetime path) |
| Georeferencing | `reconstruction/scale/georeferencing.py` | ENU transform + diagnostics | promoted only on RANSAC success | <3 matched camera/GNSS pairs | georef stage (conditional) |
| Appearance/water validators | `perception/materials/*` | validation reports | observed != albedo | defaulted roughness/metalness, invented geometry | evidence validation |

## 5. Admission decision summary

- **Admitted to production**: COLMAP SfM backend; validators used in the
  evidence path (appearance, water, identity, scale-readiness gates).
- **Admitted relative only, never metric**: relative depth providers,
  depth ensemble benchmarks, plane detection (gauge units), frame chain
  all-relative.
- **Not admitted to metric**: every metric depth provider (licence/weights
  unverified or unmeasured accuracy).
- **Not production approved**: all detection/segmentation providers.
- **No production-quality claim from synthetic evidence**: confirmed.
