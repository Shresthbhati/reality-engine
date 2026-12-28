# L6 batch B research — 2026-12-27

Researcher-web swarm, 4 agents (L6B11, L6B12, L7B1, L7B2).
Findings fed back into `.claude/worktrees/agent-a6dbbf3fbe37c1a65/.agent/LICENSES.yaml` `listed_entries`.

## Resolved in this batch (updates applied)

| Entry | What changed | Source used |
|---|---|---|
| Hierarchical 3DGS | code licence clarified: custom Inria/TUW research licence (non-commercial), README says free for non-commercial research/evaluation; no pretrained weights released (only links to third-party depth models) | github.com/graphdeco-inria/hierarchical-3d-gaussians/blob/main/LICENSE.md |
| Metric3D weights | weights licence stays unknown; code is BSD-2-Clause; HF repo JUGGHM/Metric3D has no licence tag and no model card; onnx-community conversions are third-party claims, not authoritative | huggingface.co/JUGGHM/Metric3D + github.com/YvanYin/Metric3D LICENSE |
| SAM 3D Objects | SAM License (Meta); README says checkpoints and code are under SAM License; gated with manual approval on HF; non-commercial clause not found in the grant but licence is bespoke with acceptable-use/trade-control terms; repo id is facebookresearch/sam-3d-objects, not segment-anything-3d-objects | github.com/facebookresearch/sam-3d-objects + LICENSE |
| Stable Fast 3D | Stability AI Community License, free below US$1M annual revenue, enterprise above; applies to code and weights (stabilityai/stable-fast-3d); gated auto on HF | github.com/Stability-AI/stable-fast-3d/blob/main/LICENSE.md |
| Hunyuan3D-2 / 2.1 | Tencent Hunyuan 3D 2.0 / 2.1 Community License; territory excludes EU, UK, South Korea; >1M MAU needs separate licence; outputs may not train other AI models; code and weights both restricted | github.com/Tencent-Hunyuan/Hunyuan3D-2 and Hunyuan3D-2.1 LICENSE files |
| IFC | CC-BY-ND-4.0 (buildingSMART IFC spec free to use in software with attribution; changes need written consent); ISO edition is ISO copyright (paid). This is a file-format/schema standard, not software | standards.buildingsmart.org/IFC/RELEASE/IFC4_3 + iso.org/standard/84123.html |
| STEP | ISO copyright, all rights reserved; paid single-user licence; no-cost view-only option; no software licence for the format itself | iso.org/standard/63141.html + iso.org/copyright.html |
| IGES | ANSI/US PRO/IPO-100-1996 All Rights Reserved; US PRO inactive since 2006; ANSI designation withdrawn 2013; eScholarship copy tagged CC-BY-4.0 but the document itself says all rights reserved; no SPDX identifier | eescholarship.org + paulbourke.net scan of US PRO edition |
| OBJ | proprietary Wavefront/Autodesk; 1994 spec has all-rights-reserved notice; Library of Congress says probably proprietary to Autodesk; no open licence found | loc.gov/preservation/digital/formats/fdd/fdd000507.shtml |
| PLY | Stanford PLY notice (1994): permissive but with a no-sell condition ("you do not sell the software"); not OSI-approved; the notice attaches to the spec document and sample code | gamma-web.iacs.umd.edu POWERPLANT ply.pdf (Greg Turk 1994) |
| LAS | ASPRS copyright with permission to use as a specification (attribution, no resale/promotional reuse without consent); OGC Community Standard licence for 17-030r1; no software licence for the format itself | lasformat.org + asprs.org LAS 1.4/1.5 PDF |
| USDZ / OpenUSD | OpenUSD code: TOST 1.0 (SPDX: Pixar), a modified Apache-2.0 with different trademark terms; AOUSD USD Core Specification (the USDZ/USD format spec) is CC-BY-ND-4.0; Pixar USD asset bundle is separately non-commercial for testing only | github.com/PixarAnimationStudios/OpenUSD LICENSE.txt + aousd/specifications-public core_spec.md |
| DXF | Autodesk proprietary format; no licence for the format itself; AutoCAD DXF reference documentation metadata licence read as CC-BY-NC-SA-3.0 (LoC FDD asserts this; not confirmed on an Autodesk-owned page — treat as unverified) | help.autodesk.com cloudhelp 2018 AutoCAD-DXF + loc.gov FDD 000446 |
| FBX | proprietary Autodesk FBX format; no licence for the format itself; free FBX SDK is subject to the EULA that accompanies it; redistribution terms not audited | aps.autodesk.com/developer/overview/fbx-sdk |

## Already resolved earlier in L6 (not changed this batch, but confirmed by the swarm)

- MicMac (CECILL-B), Code_Aster (GPL-3.0-only), Radiance (Radiance Software License 2.0)
- 3D Tiles (docs: 1.0 CC-BY-4.0, 1.1 OGC Document License Agreement; repo no LICENSE)
- GeoJSON (RFC 7946 code components BSD-2-Clause; RFC text under IETF Trust BCP 78)
- GeoTIFF (OGC Document License Agreement)
- SALOME (platform licence LGPL-2.1; PyQt GPL caveat; MeshGems commercial)
- Sonata (code Apache-2.0; weights facebook/sonata CC-BY-NC-4.0)
- SAGA GIS (SourceForge: GPL-2.0-or-later + LGPL-2.1-or-later saga_api)
- STL (IANA registration: 3D Systems allows payment-free use; no formal licence text found)

## Still unknown after this batch (20 entries)

These are the remaining code-licence unknowns in `listed_entries`. For commercial products, the reason is "vendor EULA not read", not "no licence exists". For ROS 2, VPI, Point Transformer V2, 3D-MPA the reason is "no official single licence located".

1. RealityCapture — commercial product; vendor EULA not read (realityscan.com/eula returned JS shell only)
2. Agisoft Metashape — commercial product; vendor EULA PDFs exist but not read
3. Autodesk Revit — commercial product; vendor EULA not read
4. 3ds Max — commercial product; autodesk.com/company/terms-of-use returned 403
5. NVIDIA Omniverse — commercial product; NVIDIA Software Licence Agreement read at high level; Product Specific Terms URL redirected to AI products terms, not audited in full
6. SketchUp — commercial product; Trimble Offering Terms v4.1 located, full clause text not audited
7. Grasshopper — commercial product; ships with Rhino; official Rhino 8 EULA does not name Grasshopper explicitly; licence stays unknown pending a dedicated clause
8. ROS 2 — library; meta-repo ros2/ros2 has no LICENSE file; constituent packages carry their own licences (rclcpp/rclpy Apache-2.0 per GitHub API); no single ROS 2 licence
9. NVIDIA VPI — library; official docs https://docs.nvidia.com/vpi/ fetched (VPI 4.1 Release) and contains no licence page link; /license.html returned 404; github.com/NVIDIA/VPI not found
10. Point Transformer V2 — learned model; github.com/Pointcept/PointTransformerV2 exists, licence field null, no LICENSE/COPYING file, README has no licence statement
11. 3D-MPA — learned model; github.com/francisengelmann/3D-MPA exists, licence field null, repo contains only README.md and docs/, README has no licence statement

Count check: 289 listed entries total; code-licence unknowns should now be these 11 plus the ones already recorded as unknown that are not in this list (e.g. some datasets and benchmark-metric entries carry `licence: None` by design). The exact remaining unknown count will be recomputed by the L6 test `test_listed_licences.py` after the YAML update.

## Related dependency licences (informational, recorded for L7 later)

From the L7B1/L7B2 agents:

- Open3D: MIT (github.com/isl-org/Open3D, not open3d/open3d)
- Manifold3D: Apache-2.0 (github.com/elalish/manifold, not elalife/manifold)
- trimesh: MIT
- numpy: BSD-3-Clause
- scipy: BSD-3-Clause
- opencv-python: wrapper MIT, bundled OpenCV Apache-2.0, wheels also LGPL (FFmpeg, Qt)
- shapely: BSD-3-Clause (bundles GEOS LGPL-2.1)
- pyproj: MIT (bundles PROJ data with own notices)
- imageio: BSD-2-Clause
- matplotlib: PSF-derived permissive, no SPDX identifier in file
- COLMAP: BSD-3-Clause (sample datasets have no stated licence)
- kornia: Apache-2.0 (code); weight repos vary, several have no licence metadata → unknown
- einops: MIT
- Pillow: MIT-CMU (BSD-like)
- huggingface_hub: Apache-2.0 (client library only; downloaded models licensed per hub repo)
- pycollada: BSD (metadata says BSD; COPYING file is the 3-clause-style text)
- IfcOpenShell: LGPL-3.0-or-later (GPLv3 + LGPLv3 additional permissions layout)
- ezdxf: MIT
- nlohmann json: MIT (single header; test data repo licence unknown)

## Swarm limits

- Only `researcher-web` agents are available from `spawn_agents`; a coding swarm is not possible here.
- Findings are external sources only; nothing was downloaded, no sign-ups, no licence terms accepted.
