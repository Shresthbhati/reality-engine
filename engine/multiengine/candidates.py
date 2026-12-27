"""Engines registered for evaluation that have no slot in the 125-slot catalogue.

``status`` "registered" means nothing is downloaded, installed or adapted; "adapter" means a standalone adapter
exists and has run here (it is still not part of the reconstruction pipeline). Licences were
read on ``CHECKED`` from ``source`` (GitHub licence API, README, or Hugging Face model card); None = not
established, never guessed. ``commercial`` is None when a licence is unread or conditional (gated,
territory or use limits, restricted required dependencies).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

CHECKED = "2026-12-26"
_GH = "https://github.com/"
_HF = "https://huggingface.co/"

NO_WEIGHTS = "none (no learned weights)"
INTEGRATE, RESEARCH, EXPERIMENTAL = "integrate", "research", "experimental"


@dataclass(frozen=True)
class Candidate:
    name: str
    category: str
    tier: str
    repo: str | None
    code_licence: str | None
    checkpoint: str | None  # exact weights the weight_licence applies to
    weight_licence: str | None
    commercial: bool | None
    source: str | None  # where the licence that decides ``commercial`` was read
    note: str = ""
    status: str = "registered"
    checked_on: str = CHECKED

    def to_dict(self) -> dict:
        return asdict(self)


def _c(name, category, tier, repo, code=None, ckpt=None, weights=None, commercial=None, note="", source=None, status="registered"):
    url = _GH + repo if repo else None
    if source is None:
        source = _HF + ckpt if ckpt and weights else url
    return Candidate(name, category, tier, url, code, ckpt, weights, commercial, source if (code or weights) else None, note, status)


GEO, DEPTH, OBJ, SLAM, MATCH = "multi_view_geometry", "depth_surface", "image_to_3d", "slam_odometry", "matching_flow"

CANDIDATES: tuple[Candidate, ...] = (
    # multi-view geometry
    _c("GLUEMAP", GEO, RESEARCH, "colmap/gluemap", "BSD-3-Clause", note="Benchmark against COLMAP; third-party dependencies and feed-forward weights are licensed separately"),
    _c("Pi3", GEO, RESEARCH, "yyfz/Pi3", "BSD-3-Clause", "yyfz233/Pi3", "CC-BY-NC-4.0", False, "README restricts weights; the model card says bsd-2-clause, the stricter one is recorded", _GH + "yyfz/Pi3"),
    _c("AliceVision", GEO, INTEGRATE, "alicevision/AliceVision", "MPL-2.0", None, NO_WEIGHTS, True, "Some optional dependencies carry their own terms"),
    # depth and surface
    _c("MoGe-2", DEPTH, RESEARCH, "microsoft/MoGe", "MIT", "Ruicheng/moge-2-vitl-normal", "CC-BY-NC-SA-4.0", False, "Card read for this checkpoint only"),
    _c("Depth Pro", DEPTH, RESEARCH, "apple/ml-depth-pro", "Apple sample code licence", "apple/DepthPro", "apple-amlr", False, "Apple research model licence"),
    _c("PatchFusion", DEPTH, INTEGRATE, "zhyever/PatchFusion", "MIT", "zhyever/PatchFusion", "MIT", True, "Base depth model it wraps has its own licence"),
    _c("UniK3D", DEPTH, EXPERIMENTAL, "lpiccinelli-eth/UniK3D", "CC-BY-NC-SA-4.0", commercial=False),
    _c("Video Depth Anything (Small)", DEPTH, INTEGRATE, "DepthAnything/Video-Depth-Anything", "Apache-2.0", "depth-anything/Video-Depth-Anything-Small", "Apache-2.0", True, "Base and Large checkpoints are CC-BY-NC-4.0"),
    _c("DepthCrafter", DEPTH, EXPERIMENTAL, "Tencent/DepthCrafter", "Tencent custom licence (non-commercial research only)", "tencent/DepthCrafter", "Tencent custom licence", False, "LICENSE read 2026-12-27: academic, research and education only; commercial/production use barred", _GH + "Tencent/DepthCrafter"),
    _c("Lotus", DEPTH, EXPERIMENTAL, "EnVision-Research/Lotus", "Apache-2.0"),
    # image to 3D
    _c("InstantMesh", OBJ, RESEARCH, "TencentARC/InstantMesh", "Apache-2.0", "TencentARC/InstantMesh", "Apache-2.0", None, "Needs nvdiffrast (NVIDIA non-commercial licence)"),
    _c("SPAR3D", OBJ, RESEARCH, "Stability-AI/stable-point-aware-3d", "Stability AI Community", "stabilityai/stable-point-aware-3d", "Stability AI Community", None, "Gated; revenue threshold; LICENSE.md read 2026-12-27 (July 5, 2024)", _GH + "Stability-AI/stable-point-aware-3d"),
    _c("TripoSG", OBJ, RESEARCH, "VAST-AI-Research/TripoSG", "MIT", "VAST-AI/TripoSG", "MIT", None, "Its pipeline uses a non-commercial background remover unless swapped"),
    _c("Step1X-3D", OBJ, INTEGRATE, "stepfun-ai/Step1X-3D", "Apache-2.0", "stepfun-ai/Step1X-3D", "Apache-2.0", True, "Dependency licences not reviewed"),
    _c("PartCrafter", OBJ, INTEGRATE, "wgsxm/PartCrafter", "MIT", "wgsxm/PartCrafter", "MIT", True, "Test whether parts are semantically meaningful; dependency licences not reviewed"),
    _c("Hi3DGen", OBJ, EXPERIMENTAL, "Stable-X/Stable3DGen", "MIT"),
    _c("Direct3D", OBJ, EXPERIMENTAL, "DreamTechAI/Direct3D", "Apache-2.0"),
    _c("Hunyuan3D-2mv", OBJ, RESEARCH, "Tencent-Hunyuan/Hunyuan3D-2", "Tencent Hunyuan community", "tencent/Hunyuan3D-2mv", "Tencent Hunyuan community", None, "Territory limits"),
    _c("Hunyuan3D-Omni", OBJ, EXPERIMENTAL, "Tencent-Hunyuan/Hunyuan3D-Omni", "Tencent Hunyuan community", "tencent/Hunyuan3D-Omni", "Tencent Hunyuan community", None, "Territory limits"),
    _c("FLiTo", OBJ, EXPERIMENTAL, None, note="No official repository confirmed"),
    _c("SHARP", OBJ, RESEARCH, "apple/ml-sharp", "Apple sample code licence", "apple/Sharp", "apple-amlr", False, "LICENSE and LICENSE_MODEL read 2026-12-27: Apple software licence + Apple ML Research Model licence", _GH + "apple/ml-sharp"),
    _c("IDOL", OBJ, EXPERIMENTAL, "yiyuzhuang/IDOL", note="No licence file in the repository (re-checked 2026-12-27 via GitHub API)"),
    _c("TripoSR", OBJ, INTEGRATE, "VAST-AI-Research/TripoSR", "MIT", "stabilityai/TripoSR", "MIT", True,
       "engine/multiengine/image_to_3d_triposr.py: generated mesh, not measured", status="adapter"),
    _c("TRELLIS.2", OBJ, RESEARCH, "microsoft/TRELLIS.2", "MIT", "microsoft/TRELLIS.2-4B", "MIT", None, "Required dependencies carry their own licences (nvdiffrast is non-commercial)"),
    # SLAM and odometry
    _c("ORB-SLAM3", SLAM, RESEARCH, "UZ-SLAMLab/ORB_SLAM3", "GPL-3.0", None, NO_WEIGHTS, False, "Copyleft"),
    _c("RTAB-Map", SLAM, INTEGRATE, "introlab/rtabmap", "BSD-3-Clause", None, NO_WEIGHTS, True, "Optional dependencies can change the licence of a build"),
    _c("Kimera", SLAM, INTEGRATE, "MIT-SPARK/Kimera-VIO", "BSD-2-Clause", None, NO_WEIGHTS, True, "Visual-inertial: needs IMU data"),
    _c("OpenVINS", SLAM, RESEARCH, "rpng/open_vins", "GPL-3.0", None, NO_WEIGHTS, False, "Copyleft; needs IMU"),
    _c("VINS-Fusion", SLAM, RESEARCH, "HKUST-Aerial-Robotics/VINS-Fusion", "GPL-3.0", None, NO_WEIGHTS, False, "Copyleft"),
    _c("SVO Pro", SLAM, RESEARCH, "uzh-rpg/rpg_svo_pro_open", "GPL-3.0", None, NO_WEIGHTS, False, "Copyleft"),
    _c("DSO", SLAM, RESEARCH, "JakobEngel/dso", "GPL-3.0", None, NO_WEIGHTS, False, "Copyleft"),
    _c("LSD-SLAM", SLAM, EXPERIMENTAL, "tum-vision/lsd_slam", "GPL-3.0", None, NO_WEIGHTS, False, "Copyleft"),
    _c("DROID-SLAM", SLAM, RESEARCH, "princeton-vl/DROID-SLAM", "BSD-3-Clause"),
    _c("DPVO", SLAM, RESEARCH, "princeton-vl/DPVO", "MIT"),
    _c("TartanVO", SLAM, EXPERIMENTAL, "castacks/tartanvo", "BSD-3-Clause"),
    _c("NICE-SLAM", SLAM, RESEARCH, "cvg/nice-slam", "Apache-2.0"),
    _c("ESLAM", SLAM, RESEARCH, "idiap/ESLAM", "Apache-2.0"),
    _c("SplaTAM", SLAM, RESEARCH, "spla-tam/SplaTAM", "BSD-3-Clause", note="Splatting rasteriser dependency has its own licence"),
    _c("MonoGS", SLAM, RESEARCH, "muskie82/MonoGS", "Imperial College licence", note="Custom licence: read before any use"),
    _c("Photo-SLAM", SLAM, RESEARCH, "HuajianUP/Photo-SLAM", "GPL-3.0", None, NO_WEIGHTS, False, "Copyleft"),
    _c("GS-SLAM", SLAM, RESEARCH, None, note="No official repository confirmed"),
    _c("Gaussian-SLAM", SLAM, RESEARCH, "VladimirYugay/Gaussian-SLAM", "MIT", note="Splatting rasteriser dependency has its own licence"),
    # matching, stereo, flow (code licence only; weights not read)
    _c("ASpanFormer", MATCH, RESEARCH, "apple/ml-aspanformer", "Apple non-commercial", commercial=False),
    _c("DKM", MATCH, RESEARCH, "Parskatt/DKM", "MIT", note="Only the MegaDepth-trained models are MIT"),
    _c("XFeat", MATCH, RESEARCH, "verlab/accelerated_features", "Apache-2.0"),
    _c("EfficientLoFTR", MATCH, RESEARCH, "zju3dv/EfficientLoFTR", "Project Registration License 1.0", note="Commercial use needs registration"),
    _c("RAFT", MATCH, RESEARCH, "princeton-vl/RAFT", "BSD-3-Clause"),
    _c("RAFT-Stereo", MATCH, RESEARCH, "princeton-vl/RAFT-Stereo", "MIT"),
    _c("CREStereo", MATCH, RESEARCH, "megvii-research/CREStereo", "Apache-2.0"),
    _c("IGEV-Stereo", MATCH, RESEARCH, "gangweiX/IGEV", "MIT"),
    _c("UniMatch", MATCH, RESEARCH, "autonomousvision/unimatch", "MIT"),
    _c("SEA-RAFT", MATCH, RESEARCH, "princeton-vl/SEA-RAFT", "BSD-3-Clause"),
    _c("FlowFormer", MATCH, RESEARCH, "drinkingcoder/FlowFormer-Official", "Apache-2.0"),
)
