"""Master registry: every technology named for Reality Engine, in its assembly line.

Being listed here means nothing has been done with it. A status above ``listed`` is read from evidence held
elsewhere (the slot catalogue, the licence-reviewed candidates, hub model smoke runs, an importable library),
never typed into this file. Licences live with those records; an entry that is only ``listed`` has not had its
licence read and must not be shipped.

    python -m engine.multiengine.master_registry            # counts per status
    python -m engine.multiengine.master_registry --mermaid  # the global assembly line
"""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

# Licence records for entries that are only listed, read from official sources (see .agent/LICENSES.yaml).
LICENCES = Path(__file__).resolve().parents[2] / ".agent" / "LICENSES.yaml"

# (number, name, ordered internal steps, engines). Steps are ">"-separated, engines ";"-separated.
_GROUPS = (
    (1, "Acquisition and sensor ingestion",
     "source discovery>ingestion>decoding>metadata extraction>timestamp synchronisation>sensor calibration>integrity validation>evidence registration>immutable storage",
     "OpenCV;FFmpeg;GStreamer;OpenNI;Intel RealSense SDK;Azure Kinect SDK;ROS 2;NVIDIA VPI;Kornia;Open3D RGB-D;PCL;PDAL;RGB camera;Stereo camera;RGB-D camera;LiDAR;Mobile phone camera;Drone camera;360 camera;Video stream;Satellite and aerial imagery;GNSS;IMU;Depth sensor;Thermal camera;Structured-light scanner;Time-of-flight sensor"),
    (2, "Input inspection and quality",
     "decode>per-image checks>pairwise overlap>coverage and capture path>difficult-surface detection>acquisition quality report",
     "Blur detection;Exposure assessment;Dynamic range;Motion blur;Rolling shutter;Resolution;Compression artifacts;Duplicate detection;Near-duplicate detection;Image overlap;Coverage assessment;Occlusion analysis;Texture richness;Reflective and transparent surface detection;Scene complexity;Capture-path analysis"),
    (3, "Camera calibration and geometry",
     "calibration evidence>camera model selection>intrinsics>distortion>extrinsics>pose consistency>reprojection error>uncertainty>validation",
     "OpenCV calibration;COLMAP camera models;Ceres Solver;GTSAM;g2o;Bundle adjustment;Intrinsic estimation;Extrinsic estimation;Distortion models;Rolling-shutter calibration;Epipolar geometry;Essential and fundamental matrices;Triangulation;PnP;RANSAC;Factor graphs;Pose graphs"),
    (4, "Feature extraction and matching",
     "image preparation>detection>descriptors>candidate pairs>matching>confidence>geometric verification>tracks>match graph>verified correspondences",
     "SuperPoint;SuperGlue;LightGlue;LoFTR;ASpanFormer;RoMa;DKM;DISK;ALIKED;XFeat;EfficientLoFTR;RAFT;RAFT-Stereo;CREStereo;IGEV-Stereo;UniMatch;SEA-RAFT;FlowFormer;DINOv2;SigLIP 2"),
    (5, "Camera recovery and photogrammetry",
     "verified correspondences>image-pair graph>incremental or global SfM>poses>triangulation>bundle adjustment>sparse cloud>dense reconstruction>confidence>validation",
     "COLMAP;GLOMAP;OpenMVG;OpenMVS;AliceVision;Meshroom;MicMac;OpenDroneMap;RealityCapture;RealityScan;Agisoft Metashape;3DF Zephyr;VGGT;DUSt3R;MASt3R;MapAnything;Pi3;GLUEMAP"),
    (6, "Depth estimation",
     "images>model selection>inference>raw depth>confidence>scale assessment>cross-view alignment>consistency>depth fusion>validated depth",
     "Depth Anything V2;Depth Anything 3;Metric3D V2;Depth Pro;MoGe;MoGe-2;PatchFusion;Marigold;GeoWizard;ZoeDepth;UniDepth V2;UniK3D;Video Depth Anything;DepthCrafter;Lotus"),
    (7, "SLAM and visual odometry",
     "sequential data>tracking>visual-inertial odometry>local mapping>loop closure>pose graph optimisation>global consistency>map>trajectory validation",
     "ORB-SLAM3;RTAB-Map;Kimera;OpenVINS;VINS-Fusion;SVO Pro;DSO;LSD-SLAM;DROID-SLAM;DPVO;TartanVO;NICE-SLAM;ESLAM;SplaTAM;MonoGS;Photo-SLAM;GS-SLAM;Gaussian-SLAM"),
    (8, "LiDAR and point-cloud processing",
     "raw data>decoding>filtering>outlier removal>registration>loop closure>alignment>analysis>quality validation",
     "FAST-LIO2;LIO-SAM;KISS-ICP;CT-ICP;hdl_graph_slam;LeGO-LOAM;TEASER++;FGR;ICP;GICP;Colored ICP;NDT;Super4PCS;SHOT;FPFH;Open3D;PCL;PDAL;CloudCompare"),
    (9, "Image-to-3D and generative reconstruction",
     "images>segmentation>model selection>conditioning>geometry>texture>topology assessment>scale assessment>evidence comparison>generated label>validation",
     "TripoSR;InstantMesh;Stable Fast 3D;TRELLIS;TRELLIS.2;Hunyuan3D-2;Hunyuan3D-2.1;Hunyuan3D-2mv;Hunyuan3D-Omni;SAM 3D Objects;PartCrafter;PartPacker;SPAR3D;TripoSG;Step1X-3D;Hi3DGen;Direct3D;FLiTo;SHARP;IDOL"),
    (10, "Object detection and segmentation",
     "image preparation>detection>segmentation>classification>instance identity>cross-view association>labels>confidence>evidence linking",
     "SAM 2;SAM 3;Grounding DINO;Grounded-SAM;Florence-2;OWL-ViT;YOLO-World;DINOv2;SigLIP 2;CLIP;Detic;Mask2Former;OneFormer;MaskDINO"),
    (11, "Point-cloud intelligence",
     "points>voxelise or sample>encoding>semantic segmentation>instance segmentation>grouping>geometric features>semantic association>confidence",
     "Point Transformer V2;Point Transformer V3;Pointcept;Concerto;Sonata;Utonia;Minkowski Engine;SPVCNN;PointGroup;SoftGroup;Mask3D;OpenScene;OpenMask3D;SegmentAnything3D;OneFormer3D;SSTNet;3D-MPA"),
    (12, "Neural rendering",
     "posed observations>representation selection>optimisation>radiance and geometry>appearance>view synthesis>consistency>render>provenance",
     "3D Gaussian Splatting;gsplat;Nerfstudio;Instant-NGP;Mip-NeRF 360;Zip-NeRF;SuGaR;2D Gaussian Splatting;Scaffold-GS;Octree-GS;Hierarchical 3DGS;NeRF;Neural surfaces;Neural SDF"),
    (13, "GIS and geospatial intelligence",
     "source>CRS identification>coordinate validation>datum transform>raster and vector ingestion>topology>feature extraction>spatial index>fusion>storage",
     "GDAL;PROJ;PDAL;PostGIS;pgRouting;GRASS GIS;WhiteboxTools;SAGA GIS;QGIS;CesiumJS;Cesium ion;3D Tiles;deck.gl;MapLibre GL;OpenLayers;TerriaJS;OpenStreetMap;CityJSON;CityGML;DEM;DSM;DTM"),
    (14, "Architectural geometry and CAD/BIM",
     "evidence>boundaries>primitives>wall, opening and column recognition>curve and surface fitting>topology>parametric representation>semantics>BIM mapping>validation",
     "Open CASCADE;CGAL;FreeCAD;IfcOpenShell;Blender;Geometry Nodes;Blender Python API;CadQuery;build123d;Manifold;libigl;Instant Meshes;OpenSubdiv;Gmsh;SALOME;IfcConvert;OpenUSD;NURBS;Bezier;B-splines;CSG;B-rep;Half-edge meshes;SDF;Autodesk Revit;Autodesk ReCap Pro;Bentley iTwin;Rhino 3D;Grasshopper;3ds Max;SketchUp"),
    (15, "World semantics and scene graph",
     "perception results>entity proposal>identity resolution>classification>spatial relations>topology>hierarchy>evidence association>validation",
     "SceneGraphFusion;ConceptGraphs;Entity identity;Parent-child hierarchy;Spatial containment;Adjacency;Connectivity;Visibility;Support relationships;Functional relationships;Object-part relationships;Temporal identity;Cross-scale references"),
    (16, "Evidence fusion and uncertainty",
     "independent observations>coordinate alignment>identity matching>comparison>uncertainty propagation>conflict detection>weighted fusion>consensus assessment>provenance-preserving output",
     "Bayesian inference;Covariance propagation;Robust estimation;RANSAC;Factor graphs;Pose graph optimisation;Multi-view consistency;Sensor fusion;Outlier detection;Confidence calibration;Conflict detection;Temporal consistency"),
    (17, "World fusion and WorldIR",
     "validated inputs>identity reconciliation>spatial reconciliation>semantic reconciliation>conflict preservation>canonical WorldIR>validation",
     "WorldIR"),
    (18, "Geometry validation and optimisation",
     "candidate>schema>topology>geometric validity>self-intersection>normals>scale>coordinates>evidence consistency>uncertainty>benchmark report>approve or reject",
     "CloudCompare;MeshLab;Open3D;CGAL;Trimesh;PyMeshLab;MeshFix;Manifold;Ceres Solver;GTSAM;g2o;SciPy;CasADi;Optuna;FiftyOne;MLflow;Weights & Biases"),
    (19, "WorldStore and versioned persistence",
     "validated WorldIR>artifact registration>atomic version>persist>integrity check>reload>lineage check>diff>recovery test",
     "WorldStore"),
    (20, "Reality Studio",
     "WorldStore>query>spatial selection>load representation>render>interact>correct>validate>commit>refresh",
     "Reality Studio"),
    (21, "Rendering, materials and lighting",
     "geometry and semantics>material assignment>texture mapping>lighting>renderer selection>render>visual QA>optimisation",
     "Three.js;Babylon.js;Filament;WebGPU;Blender Cycles;Blender Eevee;NVIDIA Omniverse;MaterialX;glTF;OpenUSD;PBR;Cook-Torrance BRDF;GGX;Subsurface scattering;Screen-space reflections;Ray tracing;Path tracing;Global illumination;Volumetric rendering;Displacement;Parallax;Triplanar mapping;Procedural materials;Water shaders;Foliage shaders"),
    (22, "Physics and simulation",
     "validated geometry>physical properties>domain>boundary conditions>solver selection>simulate>numerical validation>visualise>provenance",
     "MuJoCo;Bullet;NVIDIA PhysX;Jolt;Project Chrono;SOFA;NVIDIA Warp;Taichi;Mitsuba 3;PBRT;OpenFOAM;SU2;DualSPHysics;SPlisHSPlasH;Project Chrono FSI;Elmer FEM;CalculiX;Code_Aster;EnergyPlus;Radiance;OpenStudio;OpenModelica;Modelica"),
    (23, "Export and interoperability",
     "canonical representation>target>schema mapping>coordinate transform>geometry conversion>metadata>validate>export>round-trip check",
     "glTF;GLB;OBJ;PLY;STL;LAS;LAZ;E57;IFC;STEP;IGES;USD;USDZ;3D Tiles;CityGML;CityJSON;GeoJSON;GeoTIFF;DXF;FBX"),
    (24, "Benchmarking and continuous improvement",
     "engine output>ground-truth comparison>geometric metrics>semantic metrics>resource metrics>failure analysis>store>rank per task>routing update",
     "Ground-truth datasets;Synthetic datasets;Real-capture datasets;Reprojection error;Absolute trajectory error;Relative pose error;Depth error;Chamfer distance;F-score;Hausdorff distance;Normal consistency;Completeness;Accuracy;Semantic IoU;Instance metrics;Topological correctness;Geospatial accuracy;Runtime;Peak RAM;Peak VRAM;Failure rate;Repeatability"),
)

# The 27 global stages in order: (name, groups that do the work, numbers of the stages that must have run first).
STAGES = (
    ("Acquisition", (1,), ()), ("Input quality", (2,), (1,)), ("Calibration", (3,), (2,)), ("Job planning", (2,), (3,)),
    ("Feature correspondence", (4,), (4,)), ("Camera recovery", (3, 5), (5,)), ("Depth", (6,), (4,)),
    ("Photogrammetry", (5,), (6,)), ("SLAM", (7,), (4,)), ("LiDAR", (8,), (4,)), ("Generative reconstruction", (9,), (4,)),
    ("Semantic perception", (10,), (4,)), ("Point-cloud intelligence", (11,), (8, 10)),
    ("Registration", (8, 18), (7, 8, 9, 10)), ("Geometry processing", (18,), (14,)), ("Neural rendering", (12,), (6,)),
    ("GIS", (13,), (1,)), ("Architectural compilation", (14,), (12, 13, 15, 17)), ("Scene graph", (15,), (12, 13, 18)),
    ("Evidence fusion", (16,), (7, 11, 14, 15, 17, 19)), ("WorldIR", (17,), (20,)), ("Validation", (18,), (21,)),
    ("WorldStore", (19,), (22,)), ("Reality Studio", (20,), (23,)), ("Rendering and simulation", (21, 22), (24,)),
    ("Export", (23,), (23,)), ("Benchmarking", (24,), (22,)),
)

GROUPS = tuple({"number": n, "name": name, "steps": tuple(steps.split(">")), "engines": tuple(engines.split(";"))}
               for n, name, steps, engines in _GROUPS)

# Importable libraries: "installed" says it can be imported here, not that the product uses it.
_MODULES = {"OpenCV": "cv2", "Open3D": "open3d", "Kornia": "kornia", "Trimesh": "trimesh", "SciPy": "scipy",
            "PyMeshLab": "pymeshlab", "GDAL": "osgeo", "PROJ": "pyproj", "IfcOpenShell": "ifcopenshell", "gsplat": "gsplat",
            "GTSAM": "gtsam", "Manifold": "manifold3d", "CadQuery": "cadquery", "build123d": "build123d", "Optuna": "optuna",
            "MLflow": "mlflow", "MuJoCo": "mujoco", "COLMAP": "pycolmap"}

# Weakest to strongest.
ORDER = ("listed", "installed", "planned_slot", "registered", "probed_blocked", "downloaded", "probed_available", "loads",
         "runs", "adapter", "adapter_verified", "wired_production")


def _key(name: str) -> str:
    return re.sub(r"[^a-z0-9+]", "", name.lower())


def statuses() -> dict[str, str]:
    """``{engine name: strongest status any record supports}``."""
    from engine.multiengine import candidates, catalogue, hub_models

    found: dict[str, str] = {}

    def note(name: str, status: str) -> None:
        key = _key(name)
        if status in ORDER and ORDER.index(status) > ORDER.index(found.get(key, "listed")):
            found[key] = status

    for entry in catalogue.get_catalogue().find():
        note(entry.architecture_name, entry.integration_status.value)
    for candidate in candidates.CANDIDATES:
        note(candidate.name, candidate.status)
    for row in hub_models.status():
        note(row["name"], row["status"])
    for name, module in _MODULES.items():
        if importlib.util.find_spec(module) is not None:
            note(name, "installed")
    return {e: found.get(_key(e), "listed") for g in GROUPS for e in g["engines"]}


def listed_records() -> dict[str, dict]:
    """``{engine name: record}`` from the ``listed_entries`` section of .agent/LICENSES.yaml."""
    import yaml

    data = yaml.safe_load(LICENCES.read_text(encoding="utf-8")) or {}
    return {record["name"]: record for record in data.get("listed_entries", [])}


def registry() -> list[dict]:
    """Groups with each engine's status, kind and code licence (``None`` where no record exists)."""
    known = statuses()
    records = listed_records()

    def describe(name: str) -> dict:
        record = records.get(name)
        if record is None:
            return {"name": name, "status": known[name], "kind": None, "licence": None}
        code = record.get("code") or {}
        return {"name": name, "status": known[name], "kind": record["kind"], "licence": code.get("licence")}

    return [{**g, "engines": [describe(e) for e in g["engines"]]} for g in GROUPS]


def mermaid() -> str:
    lines = ["flowchart TD"]
    for index, (name, groups, after) in enumerate(STAGES, 1):
        lines.append(f'  S{index}["{index}. {name} (group {", ".join(map(str, groups))})"]')
        lines += [f"  S{previous} --> S{index}" for previous in after]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if "--mermaid" in args:
        print(mermaid())
        return 0
    values = list(statuses().values())
    print(f"{len(values)} entries in {len(GROUPS)} groups, {len(STAGES)} global stages")
    for status in reversed(ORDER):
        if values.count(status):
            print(f"  {status:18} {values.count(status)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
