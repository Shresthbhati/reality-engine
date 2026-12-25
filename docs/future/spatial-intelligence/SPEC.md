# Spatial intelligence: from phone photos to identities and distances

Researched 2026-12-25 from official pages only. Status: **SPEC** (nothing here is implemented or benchmarked).
"Unverified" means no official source was found or read. No weights were downloaded.

Goal: from many photos of one room, name the objects (bed, almirah, PC cabinet, laptop desk, door, window),
give the distances between them with an honest error bar, and recover columns, beams, switchboards and fans.

## 1. What the labs say in public

Training mixes are described only in general terms. None publishes a full data list; do not guess one.

| Who | Public statement | Source |
|---|---|---|
| Anthropic | Claude Haiku 5.5: public internet data, public and private datasets, opted-in user data, synthetic data; pretraining then post-training. Vision docs: coordinate and localisation outputs are approximate; counts are approximate. | anthropic.com/transparency; platform.claude.com/docs/en/build-with-claude/vision |
| OpenAI | GPT-5: public internet, partner data, user and trainer data; reasoning models use reinforcement learning. Docs: the model struggles with precise spatial localisation. o3 can crop, zoom and rotate images while reasoning, and can still misread them. | arxiv.org/abs/2601.03267; developers.openai.com/api/docs/guides/images-vision; openai.com/index/thinking-with-images |
| Google | Gemini 3 Pro: web documents, text, code, images, audio, video; crawled, licensed and user data; instruction, RL and preference data. Robotics-ER returns points and 2D boxes on a 0-1000 grid (not metres). | Gemini 3 Pro model card; ai.google.dev/gemini-api/docs/robotics-spatial |
| Meta | SAM 3: data engine with 4M concept labels. V-JEPA 2: over 1M hours of internet video. | arxiv.org/abs/2511.16719, 2506.09985 |
| Academia | SpatialVLM: 2B metric spatial Q&A from 10M real images improved distance answers. VSI-Bench: spatial reasoning is the main bottleneck. MMSI-Bench (multi-image): best open model about 30%, GPT-5 40%, humans 97%. DA3 claims better pose than VGGT on its own benchmark, trained only on public academic data. | arxiv.org/abs/2401.12168, 2412.14171, 2505.23764, 2511.10647 |

**Design rule that follows:** a language model may *name* things and *choose* which pair to measure.
It never *computes* a distance. Distances come from camera geometry (section 3).

## 2. Models: licence and fit on a 6 GB card

Hardware: RTX 4050 Laptop, 6141 MiB. The gate (`assert_production_licences`) allows Apache-2.0, MIT, BSD-2/3 only.
"Measured" VRAM comes from `perception/model_registry.py`. Every other fit is an **unverified** guess from
parameter count (about 4 bytes per parameter before activations).

| Model | Code | Weights | Default path? | 6 GB fit |
|---|---|---|---|---|
| **Pose / reconstruction** | | | | |
| COLMAP, incl. global mapper (GLOMAP moved into it) | BSD-3 | no learned weights | yes | yes |
| DA3-SMALL / BASE (pose + depth, any views) | Apache-2.0 | Apache-2.0 | **yes** | likely (0.08B / 0.12B) |
| DA3-LARGE(-1.1), GIANT, NESTED | Apache-2.0 | CC-BY-NC-4.0 (LARGE-1.1 card says Apache, README table says NC) | no | - |
| MapAnything `map-anything-apache` (and `-v1`) | Apache-2.0 | Apache-2.0 | **yes** | marginal (1.23B; v1 0.56B) |
| MapAnything `map-anything` | Apache-2.0 | CC-BY-NC-4.0 | no | - |
| VGGT-1B | custom "VGGT License" | CC-BY-NC-4.0 | no | - |
| VGGT-1B-Commercial | custom | custom AUP, gated, no military use | no (not on allow-list; owner decision) | unverified |
| VGGT-Omega | FAIR non-commercial | non-commercial, gated | no | no (6.02 GB for 1 frame) |
| DUSt3R, MASt3R | CC-BY-NC-SA-4.0 | no licence tag, training-data terms also apply | no | - |
| MUSt3R, Fast3R, CUT3R, Pi3/Pi3X | NC or BSD code | non-commercial (Pi3 HF tag conflicts with its README) | no | - |
| LightGlue + ALIKED (SuperPoint is restricted) | Apache-2.0 / BSD-3 | Apache-2.0 / BSD-3 | yes | yes |
| GeoCalib (focal + gravity) | Apache-2.0 | unverified | not until verified | unverified |
| **Metric depth** | | | | |
| DA3METRIC-LARGE | Apache-2.0 | Apache-2.0 | **yes** | likely (0.35B) |
| Depth-Anything-V2-Metric-**Indoor**-Small-hf (used today) | Apache-2.0 | **no licence tag** | no (opt-in env only) | yes |
| Depth-Anything-V2-Metric-Hypersim-Small (native format) | Apache-2.0 | Apache-2.0 tag | possible; same model as above is unverified | yes |
| Depth-Anything-V2 Small / Base+Large | Apache-2.0 | Apache-2.0 / CC-BY-NC-4.0 | Small only | yes |
| MoGe-2 / MoGe-3 | MIT | CC-BY-NC-SA-4.0 (changed 2026) | no | - |
| UniDepth | CC-BY-NC-4.0 | non-commercial | no | - |
| Depth Pro | Apple sample licence | research only (`apple-amlr`) | no | - |
| Metric3D | BSD-2 (README limits to non-commercial) | unverified | no | - |
| **Detection / segmentation / naming** | | | | |
| Grounding DINO tiny/base, MM-Grounding-DINO, OWLv2, LLMDet | Apache-2.0 | Apache-2.0 | yes | yes (tiny) |
| SAM 2.1 small | Apache-2.0 | Apache-2.0 | yes (active) | yes, measured 1670 MB |
| SAM 3 / 3.1 | custom "SAM License" | same, gated | no (custom terms: owner decision) | unverified (0.86B) |
| Florence-2 base | MIT | MIT | yes (active) | yes, measured 631 MB |
| DINOv2 small / DINOv3 | Apache / custom | Apache / custom gated | DINOv2 only | yes |
| Qwen3-VL-4B (naming, not measuring) | Apache-2.0 | Apache-2.0 | allowed | only quantised, unverified |
| **Room layout** | | | | |
| SpatialLM 1.1 | Llama 3.2 community | CC-BY-NC-4.0 / Llama | no | - |
| SceneScript | CC-BY-NC-4.0 | non-commercial | no | - |
| RoomFormer | MIT | unverified (trained on Structured3D, NC terms) | no | - |
| Plane-DUSt3R | MIT | needs NC DUSt3R weights | no | - |
| UperNet ConvNeXt-tiny (surfaces) | MIT | MIT | yes | yes |

A permissive weight tag does not clear the terms of the training data. A lawyer must check before a paid release.

**Against the repo.** Already right: NC MASt3R and the untagged indoor depth model are gated; SAM 2.1,
Florence-2, Grounding DINO, OWL, LightGlue+ALIKED are declared. Gaps: no registry entry for DA3, MapAnything,
VGGT, SAM 3 or MoGe; MASt3R is recorded as CC-BY-NC (it is NC-SA); the technology registry's VGGT row
omits the commercial checkpoint. Layout stays in our own geometry: no usable permissive layout model was found.

## 3. Photo to distance

**Intrinsics.** `K = [[f,0,cx],[0,f,cy],[0,0,1]]`, `f_px = f35 * sqrt(w²+h²) / 43.267`, centre assumed
(`apps/api/jobs.py`). Order of trust: operator value, EXIF, COLMAP's own estimate, otherwise unset.

**Poses.** COLMAP gives rotation `R`, centre `C` per photo, up to one unknown scale. A feed-forward model
(DA3, MapAnything) is only a fallback for weak-texture rooms and must win a benchmark first.

**Triangulation.** Ray of pixel `(u,v)`: `d = normalise(Rᵀ K⁻¹ [u,v,1])`. The point minimising distance to all rays
solves `Σ(I − d dᵀ) p = Σ(I − d dᵀ) C` (`triangulate_multiview_rays`). Depth error grows with range squared:
for two views with baseline `B`, `σ_Z ≈ Z² σ_px / (f B)`. So photos need a wide baseline.

**Scale from a known length.** A tape length `L` between two reconstructed points with gauge distance `g0`:
`s = L/g0`, `(σ_s/s)² = (σ_L/L)² + 2 (σ_end/g0)²` (`scale_anchors._implied`). Two or more agreeing lengths are
combined by inverse variance, with outliers rejected and held-out checks (`calibrate_distances`, exists).
A "typical door width" is a prior: state ESTIMATED, never MEASURED. Monocular metric depth is also ESTIMATED.

**Distance and its error.** `g = |p1 − p2|`, `D = s g`, `u = (p1 − p2)/g`:
`σ_D² = s² uᵀ(Σ1 + Σ2)u + g² σ_s²`. Any unknown term makes `σ_D` unknown, never zero.
All distances in a room share `s`, so their scale errors are correlated: `cov(D1,D2) ⊇ g1 g2 σ_s²`.
Report two numbers: centre-to-centre, and the gap between bounding boxes (`_aabb_distance`), labelled.
Pose error is not in `Σ` yet; until it is, coverage (section 4) is the check that the bars are honest.

**Reuse, do not rewrite:** `scale_anchors.py`, `triangulate_multiview_rays`, `reconstruction/fusion/measurements.fuse`,
`uncertainty/`. Related: `docs/future/uncertainty/UNCERTAINTY_PROPAGATION.md` (PARTIAL: producers not wired),
`docs/future/perception/MULTI_VIEW_IDENTITY.md` (says MISSING; check against BUILD_SPEC B08 before new work).

## 4. Acceptance metrics (targets, none measured)

Data: the six rooms in `benchmarks/measured_rooms/PROTOCOL.md` (not captured yet; needs a person with a laser meter).
Scale from 2 tape lengths; score only lengths **not** used for scale.

| Metric | Target |
|---|---|
| Median / 90th-percentile relative distance error | ≤ 3% / ≤ 8% |
| Truth within 2σ of the answer | 90-98% of answers |
| Photos registered | ≥ 80% |
| Same-object merges that are correct | ≥ 0.95 |
| Recall: bed, almirah, PC cabinet, desk, door, window | ≥ 0.90 |
| Recall: column, beam, switchboard, fan | ≥ 0.70 |
| Distances asked but not answered | reported, never filled with a guess |
| Peak VRAM, one model loaded at a time | ≤ 5.5 GB |

## 5. Implementation cards

Rules of BUILD_SPEC §5 apply: write the named test, see it fail, one commit, no unnamed dependency, no invented
values. All seven tests below were run on 2026-12-25 and fail today.

### SI01 — Licence records for the new models
**Level** C · **Needs** nothing
**Files:** `perception/model_registry.py`, `docs/engineering/OPEN_SOURCE_TECHNOLOGY_REGISTRY.md`; test `tests/test_model_licence_gate.py`.
```python
def test_spatial_models_are_declared():
    mr.assert_production_licences(["da3_base", "da3_metric_large", "map_anything_apache"])
    assert mr.get("mast3r_vitlarge").license == "CC-BY-NC-SA-4.0"
    with pytest.raises(mr.LicenceNotAllowedError):
        mr.assert_production_licences(["vggt_1b"])
```
Today: `KeyError: 'da3_base'`. New entries are `status="candidate"`, no hash, no VRAM figure.

### SI02 — Triangulation error bar uses pixel noise and focal length
**Level** B · **Needs** nothing
**Files:** `engine/multiengine/spatial_intelligence/association.py` (replace fixed `sigma_ang = 0.005` with
`sigma_px / fx`, `sigma_px` from reprojection residuals with a 4 px floor); test `tests/test_multi_view_association.py`.
```python
def test_covariance_shrinks_with_focal_length():
    def run(f):
        rays, target = [], np.array([0.0, 0.0, 4.0])
        for i, x in enumerate((-1.0, 1.0)):
            cam = PinholeCamera(intrinsics=CameraIntrinsics(fx=f, fy=f, cx=512, cy=384, width=1024, height=768),
                                extrinsics=CameraExtrinsics(position=Vec3(x, 0, 0), rotation=Quat.identity()))
            u, v = cam.project(Vec3(0, 0, 4.0))[:2]
            o = np.array([x, 0.0, 0.0])
            d = (target - o) / np.linalg.norm(target - o)
            rays.append(CrossViewRayCandidate(f"o{i}", f"img{i}", "bed", o, d, (u-5, v-5, u+5, v+5), cam))
        p, _, _, cov, meta = triangulate_multiview_rays(rays)
        assert p is not None, meta
        return np.trace(cov)
    assert run(800.0) / run(1600.0) == pytest.approx(4.0, rel=1e-3)
```
Today: ratio 1.0. **Do not:** divide by a focal that is unknown.

### SI03 — Distance between two objects, with an error bar
**Level** B · **Needs** SI02
**Files:** `engine/multiengine/world_scale.py` (new `pair_distance`, returns `uncertainty.quantity.Uncertain`), then use it
in `assistant/copilot_engine.py::_handle_distance`; test `tests/test_scale_anchors.py`.
```python
def test_pair_distance_propagates_points_and_scale():
    c = np.eye(3) * 1e-4
    d = pair_distance((0,0,0), c, (3,4,0), c, scale=1.0, scale_sigma=0.01)
    assert d.value == pytest.approx(5.0)
    assert d.sigma == pytest.approx(np.sqrt(2e-4 + 25e-4))
    assert pair_distance((0,0,0), c, (3,4,0), c, scale=1.0, scale_sigma=None).sigma is None
    assert pair_distance((0,0,0), None, (3,4,0), c, scale=1.0, scale_sigma=0.01).sigma is None
```
Today: `ImportError`.

### SI04 — One tape length carries its own uncertainty
**Level** C · **Needs** nothing
**Files:** `engine/multiengine/scale_anchors.py::calibrate_baseline`; test `tests/test_scale_anchors.py`.
```python
def test_single_length_keeps_stated_sigma():
    cal = calibrate_baseline(2.0, 0.90, method="door_width", sigma_m=0.009)
    assert cal.scale_m_per_gauge == pytest.approx(0.45)
    assert cal.scale_sigma == pytest.approx(0.0045)
    assert cal.status == "unvalidated"
    assert calibrate_baseline(2.0, 0.90, method="door_width").scale_sigma is None
```
Today: `TypeError`. Update the warning text: the sigma excludes endpoint picking error.

### SI05 — "PC cabinet" is a computer, not a storage cabinet
**Level** C · **Needs** nothing
**Files:** `config/ontology.yaml` (new node `electronics/computer_tower` with open-vocabulary prompts; move the
PC aliases to it); test `tests/test_ontology.py` (create if absent).
```python
def test_pc_cabinet_is_a_computer():
    o = get_default_ontology()
    for q in ("PC cabinet", "cpu cabinet", "computer tower"):
        assert o.resolve_or_unknown(q).path == "electronics/computer_tower", q
    assert o.resolve_or_unknown("storage cabinet").path == "furniture/storage/cabinet"
```
Today: "PC cabinet" resolves to `furniture/storage/cabinet`.

### SI06 — Licensed metric depth replaces the untagged checkpoint
**Level** A · **Needs** SI01
**Files:** `perception/layout/learned_models.py`; test `tests/test_model_licence_gate.py`. **New dependency:**
`depth-anything-3` (official package, Apache-2.0). Metres = `focal_px * output / 300` (official README);
confirm which image size `focal_px` refers to before wiring.
```python
def test_layout_depth_model_is_licensed():
    mr.assert_production_licences([lm.DEPTH_REGISTRY_NAME])
    assert lm.da3_metres(np.array([1.5]), focal_px=600.0)[0] == pytest.approx(3.0)
```
Today: `AttributeError`. **Do not:** run with an invented focal; skip the stage. Keep the env opt-in until
measured on a real room and under 5.5 GB.

### SI07 — Score distances against tape truth
**Level** C · **Needs** nothing
**Files:** new `benchmarks/measured_rooms/distance_metrics.py`; test `tests/test_measured_room_distances.py`.
```python
def test_score_distances():
    truth = {"bed-door": 2.0, "bed-window": 4.0, "pc-desk": 1.0}
    r = score_distances({"bed-door": (2.02, 0.02), "bed-window": (4.4, 0.05), "pc-desk": None}, truth)
    assert r["answered"] == 2 and r["abstained"] == 1
    assert r["median_rel_error"] == pytest.approx(0.055)
    assert r["coverage_2sigma"] == pytest.approx(0.5)
```
Today: `ModuleNotFoundError`.
**Then, not a card:** capture one room, and compare COLMAP with DA3-BASE and MapAnything-apache on it using SI07.
Adopt a feed-forward pose model only if it beats COLMAP on those numbers.
