"""Real COLMAP-backed IReconstructionBackend (decision: docs/RECONSTRUCTION_BACKEND_DECISION.md).

Shells out to the `colmap` CLI (feature_extractor -> exhaustive_matcher ->
mapper) and parses its COLMAP-text-format sparse output
(cameras.txt/images.txt/points3D.txt) into ReconstructionResult.

Parsing is split into pure functions (_parse_images_txt, _parse_points3d_txt)
so they're unit-testable against COLMAP's documented output format without
the binary installed. reconstruct() itself needs colmap on PATH; it raises
ReconstructionBackendUnavailableError rather than silently no-op'ing when
it isn't -- this repo doesn't have COLMAP installed, so that path is real,
not hypothetical, and must fail loudly, not fake a result.
"""

from __future__ import annotations

import dataclasses
import logging
import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Tuple

import numpy as np

from evidence.session import EvidenceItem, EvidenceKind
from provenance import Uncertainty
from reconstruction.image_names import content_name, evidence_id_of

from .colmap_config import ColmapConfig, detect_colmap_gpu
from .interface import (
    IReconstructionBackend,
    ReconstructedCameraPose,
    ReconstructedPoint,
    ReconstructionResult,
)

if TYPE_CHECKING:
    from engine.pipeline.candidate_selection import WorldArbiter


class ReconstructionBackendUnavailableError(RuntimeError):
    """Raised when the `colmap` binary isn't on PATH -- never silently skipped."""
    pass



#: Options COLMAP renamed/moved between releases. This backend is written against the current names (FeatureExtraction.* /
#: FeatureMatching.*, COLMAP >= 3.13 / 4.x); older releases (e.g. Ubuntu's 3.12.x) call the same options SiftExtraction.* /
#: SiftMatching.* and reject the new names outright ("unrecognised option"), which made every reconstruction on such a binary
#: fail at its first step and silently degrade to the single-image hypothesis.
_LEGACY_OPTION_NAMES: Dict[str, str] = {
    "--FeatureExtraction.use_gpu": "--SiftExtraction.use_gpu",
    "--FeatureExtraction.max_image_size": "--SiftExtraction.max_image_size",
    "--FeatureMatching.use_gpu": "--SiftMatching.use_gpu",
    "--FeatureMatching.num_threads": "--SiftMatching.num_threads",
    "--FeatureMatching.guided_matching": "--SiftMatching.guided_matching",
    # COLMAP 3.12.x has no Mapper.random_seed: the seed is the top-level --random_seed (measured on the 3.12.6 binary's own
    # `colmap mapper -h`, hosted run 49301898194); 4.x scopes it as --Mapper.random_seed (default -1).
    "--Mapper.random_seed": "--random_seed",
}


def uses_legacy_option_names(feature_extractor_help: str) -> bool:
    """True when ``colmap feature_extractor -h`` documents the old SiftExtraction.use_gpu spelling and not the new one.
    Unknown/empty help is NOT legacy: the current names are used, and a real mismatch still fails loudly with COLMAP's own error."""
    return "--SiftExtraction.use_gpu" in feature_extractor_help and "--FeatureExtraction.use_gpu" not in feature_extractor_help


def translate_options(args: List[str], legacy: bool) -> List[str]:
    """Rewrite the renamed option names for an older COLMAP; values and every other argument are untouched."""
    return [_LEGACY_OPTION_NAMES.get(a, a) for a in args] if legacy else list(args)

class ReconstructionStepError(RuntimeError):
    """A COLMAP pipeline step failed; carries the step's real stderr/stdout.

    `check=True` with discarded output turned every mapper/extractor failure
    into an opaque `Returned non-zero exit status 1`. Callers (and humans)
    need the actual diagnostic -- e.g. the OpenGL-context crash of a GPU
    build or the `output_path is not a directory` contract of the mapper.
    """

    def __init__(self, step: str, proc: subprocess.CompletedProcess[str],
                 command: List[str]):
        tail = (proc.stderr or "").strip().splitlines()[-15:]
        detail = "\n".join(tail) if tail else (proc.stdout or "").strip()[-800:]
        super().__init__(
            f"colmap {step} {'TIMED OUT' if '[TIMEOUT after' in (proc.stderr or '') else 'failed'} "
            f"(exit {proc.returncode})\n"
            f"command: {' '.join(command)}\n"
            f"stderr tail:\n{detail}"
        )
        self.step = step
        self.stderr = proc.stderr or ""
        self.stdout = proc.stdout or ""


def _uri_to_path(uri: str) -> Path:
    """file:// URI -> local Path, correct on every platform.

    naive `uri.replace("file://", "")` yields '/C:/...' on Windows (an
    invalid rootless path); urllib.parse.urlparse + unquote does it right
    and also decodes percent-escaped characters (spaces etc.).
    """
    from urllib.parse import unquote, urlparse
    parsed = urlparse(uri)
    if parsed.scheme in ("file", ""):
        path = unquote(parsed.path)
        # Recover malformed f"file://{windows_path}" forms (no third
        # slash): the drive prefix (or the whole backslash path) lands in
        # netloc instead of path.
        nl = parsed.netloc
        if (parsed.scheme == "file" and nl and len(nl) >= 2
                and nl[1] == ":" and (len(nl) == 2 or nl[2] in "/\\")):
            path = nl + path
        # Windows: 'file:///C:/x' parses to path '/C:/x'; Path('/C:/x') is a
        # rootless '\C:\x' that open() rejects -- strip the leading slash.
        if len(path) >= 3 and path[0] == "/" and path[1].isalpha() and path[2] == ":":
            path = path[1:]
        return Path(path)
    return Path(uri)


def _uniform_image_size(paths: List[Path]) -> bool:
    """True when there are >= 2 readable images and all share one pixel size (a header read; nothing is decoded).
    Unreadable images make this False, so the default per-image behaviour is kept rather than guessed."""
    from PIL import Image

    sizes = set()
    try:
        for p in paths:
            with Image.open(p) as im:
                sizes.add(im.size)
    except Exception:  # noqa: BLE001 -- unreadable image: keep the default
        return False
    return len(paths) >= 2 and len(sizes) == 1


def _image_names(evidence: List[EvidenceItem]) -> Dict[str, Tuple[EvidenceItem, Path]]:
    """``{file name COLMAP sees: (item, source path)}``, in the content order COLMAP will read them."""
    pairs = [(item, _uri_to_path(item.source_uri)) for item in evidence]
    return dict(sorted((content_name(item.id, src), (item, src)) for item, src in pairs))


def _size_folders(paths: List[Path]) -> Dict[Path, str] | None:
    """Map each image to its per-pixel-size folder name, or None when there is nothing to split.

    Mixed image sizes cannot share one COLMAP camera (the focal is in pixels), so tests and callers
    group them as ``size_<w>x<h>`` and use ``--ImageReader.single_camera_per_folder``. Uniform sets
    return None (the ``single_camera`` path covers them); any unreadable image returns None so the
    default per-image behaviour is kept rather than guessed. Header reads only; nothing is decoded.
    """
    from PIL import Image

    sizes: Dict[Path, tuple[int, int]] = {}
    try:
        for p in paths:
            with Image.open(p) as im:
                sizes[p] = im.size
    except Exception:  # noqa: BLE001 -- unreadable image: keep the default
        return None
    if len(set(sizes.values())) <= 1:
        return None
    return {p: f"size_{w}x{h}" for p, (w, h) in sizes.items()}


def _grouped_image_names(names: Dict[str, Path], folders: Dict[Path, str] | None) -> Dict[str, str]:
    """Map each flat workspace name to the relative name COLMAP must see.

    With ``folders`` (mixed pixel sizes) an image becomes ``size_<w>x<h>/<name>`` so
    ``--ImageReader.single_camera_per_folder`` gives each size its own camera. Uniform sets
    and trusted-intrinsics runs return the flat names unchanged.
    """
    if folders is None:
        return {name: name for name in names}
    return {name: (f"{folders[src]}/{name}" if src in folders else name) for name, src in names.items()}


def _trusted_intrinsics(evidence: List[EvidenceItem]):
    """Per-image trusted intrinsics from evidence metadata, or None.

    Recognizes metadata["intrinsics"] = {fx, fy, cx, cy} (pixels). Returns
    the shared (fx, fy, cx, cy) only when EVERY image carries the values
    and they agree to 1e-6; any missing entry or disagreement -> None, so
    partial trust never silently mixes calibrated and uncalibrated images.
    """
    values = []
    for item in evidence:
        intr = (item.metadata or {}).get("intrinsics")
        if not isinstance(intr, dict):
            return None
        try:
            values.append((float(intr["fx"]), float(intr["fy"]),
                           float(intr["cx"]), float(intr["cy"])))
        except (KeyError, TypeError, ValueError):
            return None
    if not values:
        return None
    first = values[0]
    if any(any(abs(a - b) > 1e-6 for a, b in zip(first, v)) for v in values[1:]):
        return None
    return first


def _qvec_to_rotmat(q: Tuple[float, float, float, float]) -> np.ndarray:
    """COLMAP quaternion (w, x, y, z) -> 3x3 rotation matrix."""
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def _confidence_from_reprojection_error(error_px: float) -> float:
    """Heuristic: lower reprojection error -> higher confidence, bounded (0, 1].

    ponytail: linear falloff, not a calibrated model -- replace with a
    validated error->confidence curve if reconstruction accuracy work
    needs one; this is enough to avoid reporting every point at the same
    confidence regardless of how well it triangulated.
    """
    return max(0.01, 1.0 / (1.0 + error_px))


def _parse_images_txt(text: str, evidence_id_by_name: Dict[str, str]) -> List[ReconstructedCameraPose]:
    """Parse COLMAP's images.txt. Each image occupies two lines; only the
    first (pose) line is needed here -- the second (2D point) line is
    skipped since points3D.txt already carries the reconstructed points.
    """
    poses = []
    lines = [l for l in text.splitlines() if l.strip() and not l.startswith("#")]
    for i in range(0, len(lines), 2):
        parts = lines[i].split()
        qw, qx, qy, qz = (float(x) for x in parts[1:5])
        tx, ty, tz = (float(x) for x in parts[5:8])
        name = " ".join(parts[9:])
        evidence_id = evidence_id_by_name.get(name, name)
        # COLMAP stores R, t as world->camera: x_cam = R @ x_world + t. The
        # camera CENTER in world frame is C = -R^T @ t -- NOT t itself. The
        # original code stored t, i.e. the world origin expressed in camera
        # coordinates; every downstream consumer (world compiler, Studio
        # viewport, scale anchoring) received wrong positions. Verified
        # against ground truth on the synthetic room fixture: with C, camera
        # centers match GT to <1 mm; with t they are off by ~8 m in model
        # units (~1.7 m metric).
        R = _qvec_to_rotmat((qw, qx, qy, qz))
        cx, cy, cz = -(R.T @ np.array([tx, ty, tz]))
        # Convention contract (documented on ReconstructedCameraPose and
        # enforced by consumers): position is the camera center in WORLD
        # frame and rotation is CAMERA-TO-WORLD. COLMAP's q is world->
        # camera, so the stored quaternion is its conjugate. Storing the
        # raw qvec alongside a world-frame center (the previous state)
        # mixed conventions: any consumer rotating camera-frame data with
        # it got geometry tilted by the camera's own pitch (~40 deg here),
        # which measured as ~20 deg plane tilts and zero room walls.
        inv_q = (qw, -qx, -qy, -qz)
        poses.append(ReconstructedCameraPose(
            evidence_id=evidence_id,
            position=(cx, cy, cz),
            rotation=inv_q,
        ))
    return poses


def _parse_points3d_txt(text: str, image_id_to_evidence_id: Dict[str, str]) -> List[ReconstructedPoint]:
    """Parse COLMAP's points3D.txt into ReconstructedPoint list."""
    points = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        point_id, x, y, z = parts[0], float(parts[1]), float(parts[2]), float(parts[3])
        error = float(parts[7])
        track = parts[8:]  # (IMAGE_ID, POINT2D_IDX) pairs
        source_evidence_ids = sorted({
            image_id_to_evidence_id.get(track[i], track[i]) for i in range(0, len(track), 2)
        })
        points.append(ReconstructedPoint(
            position=(x, y, z),
            track_id=point_id,
            source_evidence_ids=source_evidence_ids,
            uncertainty=Uncertainty(confidence=_confidence_from_reprojection_error(error)),
            color=(int(parts[4]), int(parts[5]), int(parts[6])),
        ))
    return points


#: Robust SIFT defaults (see ColmapReconstructionBackend.robust_sift).
#: Measured on the committed real 32-photo south-building subset
#: (COLMAP 4.2.0, GT-compared through reconstruction.evaluation):
#
#:   baseline SIFT            22/32 cams, 4438 pts, rot err 0.150 deg
#:   affine+DSP               22/32 cams, 5392 pts, rot err 0.164 deg
#:   affine+DSP + guided      31/32 cams, 11632 pts, rot err 24.6 deg
#
#: Guided matching's 9 extra cameras are a FALSE COVERAGE GAIN: it
#: forces matches through the facade's repetitive windows, warping the
#: model (per-camera errors up to 160 deg, both sub-models affected).
#: The default is therefore affine+DSP WITHOUT guided matching: more
#: points at true fidelity; cameras missing because matching cannot
#: verify them honestly stay missing (recorded, not forced).
DEFAULT_ROBUST_SIFT = True
DEFAULT_GUIDED_MATCHING = False

#: Mapper attempts, in order. COLMAP's own default seed is -1 (random every run); a fixed first seed makes a run
#: reproducible, and the later attempts only run when registration is weak: another seed, then relaxed initialisation
#: and absolute-pose thresholds (weak-texture or low-parallax captures).
COLMAP_SEED = 0

MAPPER_ATTEMPTS: Tuple[Tuple[str, ...], ...] = (
    ("--Mapper.random_seed", str(COLMAP_SEED)),
    ("--Mapper.random_seed", "1"),
    ("--Mapper.random_seed", "2", "--Mapper.init_min_tri_angle", "8", "--Mapper.abs_pose_min_num_inliers", "20",
     "--Mapper.abs_pose_min_inlier_ratio", "0.15"),
)
#: registering at least this share of the photographs ends the retries
WEAK_REGISTRATION_SHARE = 0.8


#: Leftover registration (CAMERA_REGISTRATION_AUDIT.md follow-up 1): after the mapper, photographs it did not place
#: are offered to the finished sparse model with image_registrator -> point_triangulator -> bundle_adjuster. The
#: candidate is ACCEPTED ONLY through the gate below; otherwise the mapper's model is kept and the attempt recorded.
#: Thresholds are EXPERIMENTAL (one real dataset: South Building, 32 photographs).
LEFTOVER_MIN_OBSERVATIONS = 30          # triangulated points that must observe every newly placed camera
LEFTOVER_MAX_MEAN_REPROJECTION_PX = 2.0  # model mean reprojection error limit after adding photographs
LEFTOVER_MAX_REPROJECTION_RISE_PX = 0.5  # allowed rise of mean reprojection error vs the mapper's model
LEFTOVER_MAX_ROTATION_DRIFT_DEG = 5.0    # median orientation drift of already-placed cameras
LEFTOVER_MAX_SINGLE_ROTATION_DRIFT_DEG = 10.0  # no single already-placed camera may turn more than this
LEFTOVER_MAX_CENTER_DRIFT_FRACTION = 0.02  # median centre drift of already-placed cameras / scene extent
LEFTOVER_MAX_SINGLE_CENTER_DRIFT_FRACTION = 0.10  # no single already-placed camera may move more than this


def verify_leftover_candidate(baseline, candidate) -> dict:
    """Measure whether a leftover-registration candidate is a real improvement over the mapper's model.

    A candidate is accepted only when it places MORE photographs, drops NONE, gives every newly placed camera enough
    triangulated support, leaves no newly placed camera in a weakly bridged covisibility group, keeps the model's
    reprojection error bounded, and leaves the already-placed cameras' poses essentially where they were. Returns a
    JSON-serialisable dict (``accepted`` plus the measurements and every rejection reason); never guesses.
    """
    base_ids = {p.evidence_id for p in baseline.camera_poses}
    cand_ids = {p.evidence_id for p in candidate.camera_poses}
    new_ids = sorted(cand_ids - base_ids)
    lost_ids = sorted(base_ids - cand_ids)
    facts: dict[str, object] = {
        "baseline_registered": len(base_ids), "candidate_registered": len(cand_ids),
        "newly_registered": len(new_ids), "lost_cameras": len(lost_ids),
    }
    reasons: list[str] = []
    if candidate.registration_status == "failed" or not candidate.points:
        return {**facts, "accepted": False, "reasons": ["candidate model has no usable structure"]}
    if lost_ids:
        reasons.append(f"the leftover pass dropped {len(lost_ids)} already-registered camera(s)")
    if not new_ids:
        reasons.append("no previously unregistered photograph was placed")

    from reconstruction import diagnostics as _diag

    sparse = _diag.sparse_points(candidate.points)
    support = {eid: 0 for eid in cand_ids}
    for pt in sparse:
        for eid in (getattr(pt, "source_evidence_ids", None) or []):
            if eid in support:
                support[eid] += 1
    thin_new = [eid for eid in new_ids if support[eid] < LEFTOVER_MIN_OBSERVATIONS]
    if thin_new:
        reasons.append(f"{len(thin_new)} newly placed camera(s) observe fewer than "
                       f"{LEFTOVER_MIN_OBSERVATIONS} triangulated points")
    facts["new_camera_min_observations"] = min((support[i] for i in new_ids), default=None)

    bridged = _diag.bridged_groups(candidate.points, cand_ids)
    new_set = set(new_ids)
    new_in_bridged = sorted({eid for g in bridged for eid in g["cameras"] if eid in new_set})
    if new_in_bridged:
        reasons.append(f"{len(new_in_bridged)} newly placed camera(s) sit in a weakly bridged covisibility group "
                       f"(< {_diag.BRIDGE_MIN_SHARED_POINTS} shared points to the rest)")
    facts["new_cameras_in_bridged_group"] = len(new_in_bridged)

    cand_err = (candidate.registration_stats or {}).get("mean_reprojection_error_px")
    base_err = (baseline.registration_stats or {}).get("mean_reprojection_error_px")
    facts["baseline_mean_reprojection_error_px"] = base_err
    facts["mean_reprojection_error_px"] = cand_err
    if isinstance(cand_err, (int, float)) and cand_err > LEFTOVER_MAX_MEAN_REPROJECTION_PX:
        reasons.append(f"mean reprojection error {cand_err:.2f} px exceeds {LEFTOVER_MAX_MEAN_REPROJECTION_PX:.1f} px")
    if isinstance(cand_err, (int, float)) and isinstance(base_err, (int, float)) \
            and cand_err > base_err + LEFTOVER_MAX_REPROJECTION_RISE_PX:
        reasons.append(f"mean reprojection error rose by {cand_err - base_err:.2f} px "
                       f"(limit {LEFTOVER_MAX_REPROJECTION_RISE_PX:.1f} px)")

    common = sorted(base_ids & cand_ids)
    if common:
        from reconstruction.evaluation import quat_angle_deg

        base_by = {p.evidence_id: p for p in baseline.camera_poses}
        cand_by = {p.evidence_id: p for p in candidate.camera_poses}
        rot_drift = [quat_angle_deg(base_by[i].rotation, cand_by[i].rotation) for i in common]
        base_sparse = [p for p in _diag.sparse_points(baseline.points)
                       if len(getattr(p, "position", ()) or ()) >= 3]
        if base_sparse:
            arr = np.asarray([p.position for p in base_sparse], dtype=float)
            extent = float(np.linalg.norm(arr.max(axis=0) - arr.min(axis=0)))
        else:
            extent = 0.0
        center_drift = [float(np.linalg.norm(np.asarray(base_by[i].position, dtype=float)
                                             - np.asarray(cand_by[i].position, dtype=float))) for i in common]
        med_rot = float(np.median(rot_drift))
        max_rot = float(np.max(rot_drift))
        med_center = float(np.median(center_drift))
        facts["established_rotation_drift_deg_median"] = round(med_rot, 4)
        facts["established_rotation_drift_deg_max"] = round(max_rot, 4)
        facts["scene_extent"] = extent
        facts["established_center_drift_median"] = med_center
        facts["established_center_drift_fraction"] = round(med_center / extent, 5) if extent > 0 else None
        if med_rot > LEFTOVER_MAX_ROTATION_DRIFT_DEG:
            reasons.append(f"median rotation drift of already-placed cameras is {med_rot:.2f} deg "
                           f"(limit {LEFTOVER_MAX_ROTATION_DRIFT_DEG:.1f} deg)")
        if max_rot > LEFTOVER_MAX_SINGLE_ROTATION_DRIFT_DEG:
            reasons.append(f"an already-placed camera has rotation drift {max_rot:.2f} deg "
                           f"(limit {LEFTOVER_MAX_SINGLE_ROTATION_DRIFT_DEG:.1f} deg)")
        if extent > 0 and med_center / extent > LEFTOVER_MAX_CENTER_DRIFT_FRACTION:
            reasons.append(f"median centre drift of already-placed cameras is {med_center / extent:.4f} of the scene "
                           f"extent (limit {LEFTOVER_MAX_CENTER_DRIFT_FRACTION:.3f})")
        max_center = float(np.max(center_drift))
        facts["established_center_drift_max"] = max_center
        if extent > 0 and max_center / extent > LEFTOVER_MAX_SINGLE_CENTER_DRIFT_FRACTION:
            reasons.append(f"an already-placed camera has centre drift {max_center / extent:.4f} of the scene extent "
                           f"(limit {LEFTOVER_MAX_SINGLE_CENTER_DRIFT_FRACTION:.3f})")

    return {**facts, "accepted": not reasons, "reasons": reasons or ["every left-over verification gate passed"]}


def _sift_extraction_args(robust: bool = DEFAULT_ROBUST_SIFT) -> List[str]:
    """SiftExtraction flags. Affine-shape estimation and domain-size
    pooling make SIFT robust to the viewpoint/scale variation that
    defeats baseline descriptors on repetitive architecture (measured:
    +22% verified points at unchanged fidelity)."""
    if not robust:
        return []
    return [
        "--SiftExtraction.estimate_affine_shape", "1",
        "--SiftExtraction.domain_size_pooling", "1",
    ]


def _sift_matching_args(guided: bool = DEFAULT_GUIDED_MATCHING) -> List[str]:
    """FeatureMatching flags. Guided matching is OPT-IN ONLY: measured
    on real repetitive-architecture data it registers more cameras but
    corrupts the model (see DEFAULT_GUIDED_MATCHING comment). Callers
    who opt in accept that tradeoff explicitly."""
    if not guided:
        return []
    return ["--FeatureMatching.guided_matching", "1"]


def _collect_submodels(sparse_dir: Path, convert):
    """Sorted numeric sub-model directories under the mapper's output.
    `convert` (the model_converter wrapper) is applied to each when
    provided. Empty list means the mapper produced nothing, which the
    caller reports honestly."""
    if not sparse_dir.is_dir():
        return []
    dirs = sorted(
        (d for d in sparse_dir.iterdir() if d.is_dir() and d.name.isdigit()),
        key=lambda d: int(d.name),
    )
    if convert is not None:
        for d in dirs:
            convert(d)
    return dirs


def _convert_model_to_txt(run_fn, model_dir: Path) -> None:
    """Convert one binary sub-model to TXT in place via model_converter."""
    run_fn("model_converter",
           ["--input_path", str(model_dir), "--output_path", str(model_dir),
            "--output_type", "TXT"])


def _subprocess_env(colmap_path: str) -> Dict[str, str]:
    """COLMAP's Windows CLI builds still construct a QApplication (for GUI
    code paths compiled into the same binary) and abort with a Qt platform
    plugin dialog unless QT_QPA_PLATFORM is forced headless -- verified by
    running the real binary, not a hypothetical. Points QT_PLUGIN_PATH at
    the plugins/ directory the official Windows release ships as a sibling
    of bin/; a no-op on platforms where COLMAP doesn't need it (Qt ignores
    an unused plugin path).
    """
    import os
    env = dict(os.environ)
    env["QT_QPA_PLATFORM"] = "offscreen"
    plugins_dir = Path(colmap_path).resolve().parent.parent / "plugins"
    if plugins_dir.is_dir():
        env["QT_PLUGIN_PATH"] = str(plugins_dir)
    return env


#: Native COLMAP on Windows crashes (exit 0xC0000409, no message) once a file it opens exceeds MAX_PATH (260).
#: The deepest paths under a workspace add ~90 characters (dense/<n>/stereo/depth_maps/<image>.geometric.bin).
MAX_WORKSPACE_PATH_CHARS = ColmapConfig.max_workspace_path_chars   # default ceiling; ColmapConfig can override per run


log = logging.getLogger(__name__)


class WorkspacePathTooLong(RuntimeError):
    """The COLMAP workspace path would push COLMAP's own file paths past what Windows allows."""


def _check_workspace_path(ws: Path) -> None:
    """Fail EARLY with the real cause instead of a native crash whose only symptom is an exit code."""
    config = ColmapConfig.from_file()
    if os.name == "nt" and len(str(Path(ws).resolve())) > config.max_workspace_path_chars:
        raise WorkspacePathTooLong(
            f"COLMAP workspace path is {len(str(Path(ws).resolve()))} characters (limit {config.max_workspace_path_chars}); "
            "native COLMAP on Windows crashes silently beyond ~260 characters including file names. "
            "Point WORLDSTORE_ROOT at a shorter directory.")


class ColmapReconstructionBackend(IReconstructionBackend):
    def __init__(self, colmap_binary: str = "colmap", use_gpu: bool | None = None,
                 robust_sift: bool | None = None, guided_matching: bool | None = None,
                 dense_mvs: bool | None = None, artifact_store=None, session=None,
                 config: ColmapConfig | None = None, deterministic: bool | None = None):
        # Explicit kwargs win over the config file/defaults (None = "not given"); ignoring them
        # silently turned dense_mvs=True into a sparse-only run.
        base = config if config is not None else ColmapConfig.from_file()
        overrides = {k: v for k, v in (("use_gpu", use_gpu), ("robust_sift", robust_sift),
                                       ("guided_matching", guided_matching), ("dense_mvs", dense_mvs),
                                       ("deterministic", deterministic))
                     if v is not None}
        self._config = dataclasses.replace(base, **overrides)
        if colmap_binary == "colmap":
            # Resolve through the single COLMAP locator (env > settings > PATH >
            # common dirs). An explicitly passed path keeps caller precedence.
            try:
                from engine.core.tool_locate import locate_colmap
                _located = locate_colmap()
                self._colmap_binary = _located.path or colmap_binary
            except Exception:
                self._colmap_binary = colmap_binary
        else:
            self._colmap_binary = colmap_binary
        self.deterministic = self._config.deterministic
        #: Optional reconstruction.colmap_session.ColmapSession. When set, the workspace
        #: PERSISTS between runs and new photographs are registered into the previous sparse
        #: model with `image_registrator` (see _reconstruct_in_session); when None the backend
        #: behaves exactly as before (temporary workspace, full reconstruction every time).
        self.session = session
        #: what the last reconstruct() actually did (mode, counts, timings); {} for the
        #: sessionless path. Surfaced in the version report -- never inferred.
        self.last_run_info: Dict[str, object] = {}
        #: Optional engine.pipeline.candidate_selection.WorldArbiter (assess(result, tag) / choose(a, b)).
        #: When set, incremental-vs-full is decided by how each candidate evolves the WORLD, not by how
        #: many photographs it registered. None keeps the registration-count rule.
        self.candidate_arbiter: WorldArbiter | None = None
        # Default False: the official Windows release used here is a
        # no-GPU build ("without GPU support" per its own version banner);
        # passing use_gpu=1 against it fails every step. A CUDA build
        # should pass use_gpu=True explicitly.
        self._use_gpu = self._config.use_gpu if use_gpu is None else bool(use_gpu)
        #: Affine-shape + domain-size-pooling SIFT. Measured default ON:
        #: +22% verified points at unchanged fidelity on the committed
        #: real 32-photo subset. Costs ~3x extraction time (CPU-only in
        #: COLMAP); opt out explicitly.
        #: None defers to the config; an explicit True/False is honoured (it used to be silently ignored).
        self.robust_sift = self._config.robust_sift if robust_sift is None else bool(robust_sift)
        #: Guided matching. Default OFF -- measured FALSE COVERAGE on
        #: repetitive architecture (31/32 cameras but 24.6 deg median
        #: rotation error vs 0.164 deg without). Opt in only when the
        #: capture lacks repetitive structures.
        self.guided_matching = self._config.guided_matching if guided_matching is None else bool(guided_matching)
        #: Dense-MVS continuation. Default OFF (heavyweight, GPU-bound):
        #: when True, reconstruct() continues the mapper's sparse model
        #: through image_undistorter -> patch_match_stereo ->
        #: stereo_fusion IN THE SAME WORKSPACE and attaches the parsed
        #: fused cloud to the result (dense_points/dense_report). The
        #: binary must PROBE as dense-capable before any compute is
        #: spent; a dense failure raises rather than degrading into a
        #: sparse-only success.
        self.dense_mvs = self._config.dense_mvs if dense_mvs is None else bool(dense_mvs)
        #: why affine SIFT was abandoned in the last run, or None
        self.sift_fallback: str | None = None
        self.matching_fallback: str | None = None
        #: Optional ArtifactStore. When set AND dense_mvs=True, the
        #: fused cloud is ingested through the canonical chain
        #: (parse -> PointCloudData -> content-addressed artifact)
        #: INSIDE the workspace lifetime. This is not decoration: the
        #: backend deletes its workspace on return, so a fused.ply left
        #: on disk there is an ORPHANED artifact by construction
        #: (measured 2026-09-21 -- the first real dense run's fused.ply
        #: died with the temp dir). Without a store the parsed cloud
        #: still travels on dense_points, and the report says no
        #: artifact was persisted.
        self.artifact_store = artifact_store

    def _get_colmap_version(self) -> str:
        """Query COLMAP binary version string (BUILD_SPEC B12)."""
        import subprocess
        try:
            res = subprocess.run([self._colmap_binary, "version"], capture_output=True, text=True, timeout=5)
            if res.returncode == 0 and res.stdout.strip():
                return res.stdout.strip().splitlines()[0]
        except Exception:
            pass
        return "COLMAP (unknown version)"

    def is_deterministic(self, n_images: int) -> bool:
        """Deterministic policy: True for <= 60 images by default or when configured."""
        if self.deterministic is not None:
            return bool(self.deterministic)
        return n_images <= 60

    # ---- orchestrator integration (reconstruction/orchestrator.py) ----
    # availability_probe: can COLMAP run in this environment at all?
    # Zero-arg -> (ok, detail); lets the orchestrator decline this backend
    # BEFORE execution when the binary is missing, instead of discovering
    # it via a caught ReconstructionBackendUnavailableError. Same check the
    # reconstruct() path performs, factored so both use one truth.
    def _colmap_available(self):
        colmap_path = None
        if os.path.isfile(self._colmap_binary):
            colmap_path = self._colmap_binary
        else:
            colmap_path = self._colmap_binary if os.path.isfile(self._colmap_binary) else shutil.which(self._colmap_binary)
        if colmap_path is None:
            try:
                from engine.core.tool_locate import not_found_message
                detail = not_found_message()
            except Exception:
                detail = (
                    f"COLMAP was not found: '{self._colmap_binary}' not on PATH; "
                    "install COLMAP and set REALITY_COLMAP_PATH."
                )
            return False, detail
        return True, f"colmap binary found: {colmap_path}"

    availability_probe = _colmap_available

    # accepts: COLMAP's mapper is iterative SfM over imagery; refuse below
    # the two-view floor so the orchestrator records a DECLINE (try the
    # next backend) rather than a failed registration run.
    def _accepts_evidence(self, evidence: List[EvidenceItem]):
        image_evidence = [
            e for e in evidence
            if e.kind in (EvidenceKind.PHOTO, EvidenceKind.VIDEO)
        ]
        if len(image_evidence) < 2:
            return False, (
                f"COLMAP needs >= 2 PHOTO/VIDEO items, got {len(image_evidence)}"
            )
        return True, f"{len(image_evidence)} image item(s) accepted"

    accepts = _accepts_evidence

    def reconstruct(self, evidence: List[EvidenceItem]) -> ReconstructionResult:
        image_evidence = [e for e in evidence if e.kind in (EvidenceKind.PHOTO, EvidenceKind.VIDEO)]
        if len(image_evidence) < 2:
            return ReconstructionResult(points=[], camera_poses=[], registration_status="failed")

        colmap_path = self._colmap_binary if os.path.isfile(self._colmap_binary) else shutil.which(self._colmap_binary)
        if colmap_path is None:
            raise ReconstructionBackendUnavailableError(
                f"'{self._colmap_binary}' not found on PATH -- COLMAP must be installed "
                "to run real reconstruction (see docs/RECONSTRUCTION_BACKEND_DECISION.md)"
            )
        env = _subprocess_env(colmap_path)
        gpu_flag = self._gpu_flag()
        self.sift_fallback = None
        self.matching_fallback = None

        # Dense continuation is an explicit opt-in, and its capability
        # precondition is checked BEFORE any compute is spent: a binary
        # that cannot run patch_match_stereo must be refused with the
        # dense-specific reason, not after minutes of sparse SfM.
        if self.dense_mvs:
            from reconstruction.dense_pipeline import dense_mvs_available
            if not dense_mvs_available(self._colmap_binary):
                from reconstruction.dense_pipeline import (
                    DenseMVSUnavailableError,
                )
                raise DenseMVSUnavailableError(
                    f"COLMAP '{self._colmap_binary}' does not list "
                    "patch_match_stereo in its help -- this build cannot "
                    "run dense MVS (dense_mvs=True was requested); "
                    "refusing to spend compute on a chain that cannot "
                    "complete"
                )

        if self.session is not None:
            return self._reconstruct_in_session(image_evidence, env, gpu_flag)

        with tempfile.TemporaryDirectory(prefix="colmap_") as tmp_workspace:
            workspace = Path(tmp_workspace)
            image_dir = workspace / "images"
            image_dir.mkdir()
            evidence_id_by_name = {}
            trusted_intrinsics = _trusted_intrinsics(image_evidence)
            extractor_args: List[str] = []
            if trusted_intrinsics is not None:
                fx, fy, cx, cy = trusted_intrinsics
                extractor_args = [
                    "--ImageReader.camera_model", "PINHOLE",
                    "--ImageReader.camera_params", f"{fx},{fy},{cx},{cy}",
                ]
            is_det = self.is_deterministic(len(image_evidence))
            sources = {name: src for name, (_, src) in _image_names(image_evidence).items()}
            # Mixed pixel sizes cannot share one camera: give each size its own folder, and COLMAP
            # gives each folder its own camera. Trusted intrinsics already pin one shared camera.
            folders = _size_folders(list(sources.values())) if trusted_intrinsics is None else None
            if folders is not None:
                extractor_args += ["--ImageReader.single_camera_per_folder", "1"]
            for dest_name, rel_name in _grouped_image_names(sources, folders).items():
                src = sources[dest_name]
                (image_dir / rel_name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(src, image_dir / rel_name)
                evidence_id_by_name[rel_name] = evidence_id_of(dest_name)

            def _run(step: str, args: List[str]) -> None:
                self._run_step(step, args, env)

            db_path = workspace / "database.db"
            matching_gpu = self._extract_features(
                ["--database_path", str(db_path), "--image_path", str(image_dir), *extractor_args], env, gpu_flag)
            matcher_extra = ["--FeatureMatching.num_threads", "1"] if is_det else []
            self._match(["--database_path", str(db_path),
                         *_sift_matching_args(guided=self.guided_matching), *matcher_extra], env, matching_gpu)
            sparse_dir = workspace / "sparse"
            sparse_dir.mkdir()
            mapper_args = ["--database_path", str(db_path),
                           "--image_path", str(image_dir),
                           "--output_path", str(sparse_dir)]
            if trusted_intrinsics is not None:
                # Pinned calibration: BA must NOT refine intrinsics. Measured
                # on this repo's synthetic room fixture: with free focal
                # refinement on a planar-dominated scene, BA drifted fx to
                # ~1447 and fy to ~2039 (true: 1160) and produced a
                # self-consistent model whose camera rotations were ~16 deg
                # WRONG -- silent pose corruption that reprojection error
                # never revealed. Pinning keeps poses truthful.
                mapper_args += ["--Mapper.ba_refine_focal_length", "0",
                                "--Mapper.ba_refine_extra_params", "0"]
            _run("mapper", mapper_args + list(MAPPER_ATTEMPTS[0]))   # reproducible: COLMAP's default seed is random

            # The mapper may split the capture into MULTIPLE sub-models
            # (sparse/0, sparse/1, ...). Reading only `0` silently
            # dropped real registered cameras -- measured on the
            # committed 32-photo south-building subset: 22 cameras in
            # `0` and 13 more in `1` under robust SIFT. Every sub-model
            # is collected, parsed, and merged through the canonical
            # registration machinery (refusals reported, never
            # identity-placed).
            sparse_result, _model_dirs, _reference = self._parse_sparse_dir(
                sparse_dir, evidence_id_by_name, len(image_evidence), env)

            self.last_run_info = {
                "colmap_version": self._get_colmap_version(),
                "seed": 0,
                "deterministic": is_det,
            }

            if not self.dense_mvs:
                return sparse_result
            return self._continue_dense(
                workspace=workspace, image_dir=image_dir,
                sparse_result=sparse_result,
                evidence_id_by_name=evidence_id_by_name,
            )

    # ------------------------------------------------------------------ shared steps
    def _legacy_option_names(self, env: Dict[str, str]) -> bool:
        """Does this COLMAP binary spell the renamed options the old way? Probed once per backend from its own ``-h`` output."""
        cached = getattr(self, "_legacy_names", None)
        if cached is None:
            try:
                probe = subprocess.run([self._colmap_binary, "feature_extractor", "-h"], capture_output=True, text=True,
                                       env=env, timeout=60)
                cached = uses_legacy_option_names((probe.stdout or "") + (probe.stderr or ""))
            except (OSError, subprocess.SubprocessError):
                cached = False
            self._legacy_names = cached
        return cached

    def _gpu_flag(self) -> str:
        use = self._config.use_gpu
        if use is None or os.environ.get("RE_COLMAP_GPU", "").strip():
            use = detect_colmap_gpu(self._colmap_binary)["use_gpu"]
        return "1" if use else "0"

    def _extract_features(self, args: List[str], env: Dict[str, str], gpu_flag: str) -> str:
        """Run feature_extractor and return the use_gpu flag the matcher should use. Affine-shape SIFT extraction is
        CPU-only and memory-hungry; when it fails, standard SIFT (GPU when available) keeps the multi-view result. Affine
        descriptors are matched on the CPU unless ``RE_GPU_MATCHING=1``: GPU matching is far faster but not verified
        deterministic (camera poses differed by photo order in one run)."""
        if self.robust_sift:
            try:
                self._run_step("feature_extractor",
                               [*args, *_sift_extraction_args(robust=True), "--FeatureExtraction.use_gpu", "0"], env)
                return gpu_flag if os.environ.get("RE_GPU_MATCHING") == "1" else "0"
            except ReconstructionStepError as exc:
                self.sift_fallback = f"affine SIFT failed, used standard SIFT: {str(exc).splitlines()[0]}"
                log.warning("%s\n%s", self.sift_fallback, exc.stderr[-4000:])
        self._run_step("feature_extractor", [*args, "--FeatureExtraction.use_gpu", gpu_flag], env)
        return gpu_flag

    def _match(self, args: List[str], env: Dict[str, str], gpu_flag: str) -> None:
        """exhaustive_matcher on the GPU when there is one, else (or if that fails, e.g. out of VRAM) on the CPU."""
        try:
            self._run_step("exhaustive_matcher", [*args, "--FeatureMatching.use_gpu", gpu_flag], env)
        except ReconstructionStepError as exc:
            if gpu_flag == "0":
                raise
            self.matching_fallback = f"GPU matching failed, used CPU: {str(exc).splitlines()[0]}"
            log.warning("%s\n%s", self.matching_fallback, exc.stderr[-4000:])
            self._run_step("exhaustive_matcher", [*args, "--FeatureMatching.use_gpu", "0"], env)

    def _run_step(self, step: str, args: List[str], env: Dict[str, str]) -> None:
        # Bounded, OWNED subprocess lifecycle: a hung COLMAP step
        # must fail explicitly instead of outliving its job, and a
        # cancelled/timed-out job must not leave the child behind.
        # The API-level job timeout is the outer bound; this
        # per-process bound also protects direct (CLI) users.
        # List-argv, no shell: ownership changes nothing about how
        # the command is constructed.
        from reconstruction.proc import run_owned

        args = translate_options(args, self._legacy_option_names(env))
        try:
            timeout_s = float(os.environ.get("COLMAP_SUBPROCESS_TIMEOUT_SECONDS", "3600"))
        except ValueError:
            timeout_s = 3600.0
        try:
            proc = run_owned(
                [self._colmap_binary, step, *args],
                capture_output=True, env=env, text=True, timeout=timeout_s,
            )
        except subprocess.TimeoutExpired as exc:
            timeout_stdout = (exc.stdout if isinstance(exc.stdout, str)
                              else exc.stdout.decode("utf-8", "replace") if exc.stdout else "")
            timeout_stderr = (exc.stderr if isinstance(exc.stderr, str)
                              else exc.stderr.decode("utf-8", "replace") if exc.stderr else "")
            raise ReconstructionStepError(
                step,
                subprocess.CompletedProcess(
                    args=[self._colmap_binary, step, *args], returncode=-1,
                    stdout=timeout_stdout,
                    stderr=timeout_stderr + f"\n[TIMEOUT after {timeout_s:.0f}s]",
                ),
                [self._colmap_binary, step, *args],
            ) from exc
        if proc.returncode != 0:
            raise ReconstructionStepError(step, proc, [self._colmap_binary, step, *args])

    def _parse_model_dir(self, model_dir: Path, evidence_id_by_name: Dict[str, str],
                         n_input: int, env: Dict[str, str]) -> ReconstructionResult:
        """One COLMAP model directory -> ReconstructionResult (converts binary -> TXT in place)."""
        self._run_step("model_converter",
                       ["--input_path", str(model_dir), "--output_path", str(model_dir),
                        "--output_type", "TXT"], env)
        images_txt = (model_dir / "images.txt").read_text()
        points3d_txt = (model_dir / "points3D.txt").read_text()
        try:
            return self._parse_model_txt(model_dir.name, images_txt, points3d_txt, evidence_id_by_name, n_input)
        except (ValueError, IndexError) as exc:
            # A malformed/truncated model is a failed COLMAP step, not a bare ValueError: typed, names the
            # step, and lets the incremental path fall back to a full rebuild.
            proc = subprocess.CompletedProcess(
                args=[self._colmap_binary, "model_converter"], returncode=0, stdout="",
                stderr=f"unparseable images.txt/points3D.txt in {model_dir.name}: {type(exc).__name__}: {exc}")
            raise ReconstructionStepError("model_parse", proc, [self._colmap_binary, "model_parse"]) from exc

    def _parse_model_txt(self, name: str, images_txt, points3d_txt, evidence_id_by_name, n_input) -> ReconstructionResult:
        poses = _parse_images_txt(images_txt, evidence_id_by_name)
        image_id_to_evidence_id = {}
        for line in images_txt.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 10:
                continue
            img_name = " ".join(parts[9:])
            image_id_to_evidence_id[parts[0]] = evidence_id_by_name.get(img_name, img_name)
        points = _parse_points3d_txt(points3d_txt, image_id_to_evidence_id)

        status = "success" if len(poses) == n_input else "partial"
        if not points:
            status = "failed"
        errors, track_lens = [], []
        for line in points3d_txt.splitlines():
            parts = line.split()
            if len(parts) >= 9 and not line.startswith("#"):
                errors.append(float(parts[7]))
                track_lens.append((len(parts) - 8) // 2)
        stats = {
            "name": name,
            "n_input": n_input,
            "registered_images": len(poses),
            "points": len(points),
            "mean_reprojection_error_px": float(np.mean(errors)) if errors else None,
            "mean_track_length": float(np.mean(track_lens)) if track_lens else None,
        }
        return ReconstructionResult(points=points, camera_poses=poses, registration_status=status,
                                    registration_stats=stats)

    def _parse_sparse_dir(self, sparse_dir: Path, evidence_id_by_name: Dict[str, str],
                          n_input: int, env: Dict[str, str]):
        """The mapper's output directory -> (merged ReconstructionResult, model dirs, reference name).

        The mapper may split the capture into MULTIPLE sub-models (sparse/0, sparse/1, ...). Reading
        only `0` silently dropped real registered cameras -- measured on the committed 32-photo
        south-building subset: 22 cameras in `0` and 13 more in `1` under robust SIFT. Every
        sub-model is collected, parsed, and merged through the canonical registration machinery
        (refusals reported, never identity-placed)."""
        model_dirs = _collect_submodels(sparse_dir, None)
        if not model_dirs:
            proc = subprocess.CompletedProcess(
                args=[self._colmap_binary, "mapper"], returncode=0,
                stdout="", stderr="mapper produced no sub-model directories",
            )
            raise ReconstructionStepError("mapper", proc, [self._colmap_binary, "mapper"])
        model_results = {
            d.name: self._parse_model_dir(d, evidence_id_by_name, n_input, env) for d in model_dirs
        }
        # The most complete sub-model is the reference frame.
        reference = max(sorted(model_results), key=lambda n: len(model_results[n].points))
        if len(model_results) == 1:
            return next(iter(model_results.values())), model_dirs, reference
        from dataclasses import replace

        from reconstruction.merge import merge_submodel_results

        merged, _merge_report = merge_submodel_results(model_results, reference=reference)
        comps = [s for n in sorted(model_results)
                 if (s := model_results[n].registration_stats) is not None]
        merged_ids = {p.evidence_id for p in merged.camera_poses}
        errs = [(c["mean_reprojection_error_px"], c["points"]) for c in comps
                if c["mean_reprojection_error_px"] is not None]
        npts = sum(w for _, w in errs)
        stats = {
            "n_input": n_input,
            "registered_images": len(merged_ids),
            "points": len(merged.points),
            "mean_reprojection_error_px": (sum(e * w for e, w in errs) / npts) if npts else None,
            "mean_track_length": None,
            "components": comps,
        }
        return replace(merged, registration_stats=stats), model_dirs, reference

    # ------------------------------------------------------- incremental registration
    def _reconstruct_in_session(self, image_evidence: List[EvidenceItem], env: Dict[str, str],
                                gpu_flag: str) -> ReconstructionResult:
        """Reconstruct inside the persistent per-world COLMAP session.

        First run (or an unusable prior state): the normal full pipeline, kept on disk.
        Later runs: features are extracted for the NEW photographs only, they are matched
        against everything already in the database, and `colmap image_registrator` places
        every not-yet-registered photograph (new ones AND earlier ones that were waiting)
        into the PREVIOUS sparse model, followed by `bundle_adjuster`. Established camera
        poses are kept as the starting point instead of being re-solved from scratch.

        A full mapper run on the same database is only tried when photographs remain
        unregistered after the incremental step (it costs no re-extraction/matching), and it
        replaces the incremental model only if it registers strictly MORE photographs.
        Everything done is recorded in ``last_run_info`` -- the caller never has to guess
        which strategy produced a model.
        """
        import time

        t_start = time.time()
        timings: Dict[str, float] = {}

        def timed(label, fn):
            t0 = time.time()
            try:
                return fn()
            finally:
                timings[label] = round(time.time() - t0, 2)

        n_input = len(image_evidence)
        is_det = self.is_deterministic(n_input)
        trusted = _trusted_intrinsics(image_evidence)
        # A photo the session already holds keeps its committed name: database.db and the model refer to it.
        committed = (self.session.committed_manifest() or {}).get("images", {})
        kept = {eid: Path(name).name for name, eid in committed.items()}
        by_name = {kept.get(item.id, name): (item, src) for name, (item, src) in _image_names(image_evidence).items()}
        # Unknown intrinsics and one pixel size across the set: one device took these, so solve ONE shared camera.
        # Per-image cameras let COLMAP fit a different focal to every photo (observed spread 694-1109 px plus a
        # diverged 150,712 px camera on a ten-photo room), which no downstream stage can use.
        single_camera = trusted is None and _uniform_image_size([p for _, p in by_name.values()])
        folders = _size_folders([p for _, p in by_name.values()]) if trusted is None else None
        signature = {"robust_sift": bool(self.robust_sift), "guided_matching": bool(self.guided_matching),
                     "trusted_intrinsics": list(trusted) if trusted is not None else None}
        if single_camera:
            signature["single_camera"] = True   # only when on: states committed before this keep their signature
        if folders is not None:
            signature["size_folders"] = True    # a layout change must invalidate a flat-name prior state
            grouped = _grouped_image_names({n: src for n, (_, src) in by_name.items()}, folders)
            by_name = {grouped[n]: value for n, value in by_name.items()}
        evidence_id_by_name = {n: it.id for n, (it, _) in by_name.items()}

        ws, prior = self.session.begin(signature, by_name)
        _check_workspace_path(ws)
        image_dir = ws / "images"
        image_dir.mkdir(exist_ok=True)
        # "new" = not in the committed manifest. Deciding this from which files happen to exist on
        # disk would silently skip an image copied by a run that crashed before extracting it.
        known = set(prior["images"]) if prior else set()
        new_names = [n for n in by_name if n not in known]
        for n in new_names:
            (image_dir / n).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(by_name[n][1], image_dir / n)
        db_path = ws / "database.db"
        extractor_args: List[str] = []
        if trusted is not None:
            fx, fy, cx, cy = trusted
            extractor_args = ["--ImageReader.camera_model", "PINHOLE",
                              "--ImageReader.camera_params", f"{fx},{fy},{cx},{cy}"]
        if single_camera:
            extractor_args += ["--ImageReader.single_camera", "1"]
        if folders is not None:
            extractor_args += ["--ImageReader.single_camera_per_folder", "1"]
        pinned = ["--Mapper.ba_refine_focal_length", "0", "--Mapper.ba_refine_extra_params", "0"] \
            if trusted is not None else []

        def run(step, args):
            self._run_step(step, args, env)

        def extract_and_match(only_new: bool):
            args = ["--database_path", str(db_path), "--image_path", str(image_dir), *extractor_args]
            if only_new:
                lst = ws / "new_images.txt"
                lst.write_text("\n".join(new_names) + "\n")
                args += ["--image_list_path", str(lst)]
            cpu_or_gpu = self._extract_features(args, env, gpu_flag)
            matcher_extra = ["--FeatureMatching.num_threads", "1"] if is_det else []
            self._match(["--database_path", str(db_path), *_sift_matching_args(guided=self.guided_matching),
                         *matcher_extra], env, cpu_or_gpu)

        mapper_attempts_log: List[Dict[str, object]] = []

        def full_mapper():
            """Mapper with a PINNED seed (COLMAP's default seed is -1 = random every run, so identical photos registered
            3 to 13 of 10 cameras), retried on weak registration with the next seed and then relaxed thresholds: features
            and matches are already in the database, so a retry is cheap. The best attempt (most cameras, then points)
            becomes ``sparse_full``; every attempt is recorded in ``info['mapper_attempts']``."""
            mapper_attempts_log.clear()
            best = None   # (score, parsed result tuple, attempt dir)
            last_error: ReconstructionStepError | None = None
            for k, extra in enumerate(MAPPER_ATTEMPTS):
                out = ws / f"sparse_full_try{k}"
                shutil.rmtree(out, ignore_errors=True)
                out.mkdir()
                try:
                    run("mapper", ["--database_path", str(db_path), "--image_path", str(image_dir),
                                   "--output_path", str(out), *pinned, *extra])
                    parsed = self._parse_sparse_dir(out, evidence_id_by_name, n_input, env)
                except ReconstructionStepError as exc:
                    last_error = exc
                    mapper_attempts_log.append({
                        "attempt": k, "args": list(extra), "registered": 0, "points": 0,
                        "error": f"{exc.step}: {str(exc).splitlines()[0]}",
                    })
                    continue
                n_reg, n_pts = len(parsed[0].camera_poses), len(parsed[0].points)
                mapper_attempts_log.append({"attempt": k, "args": list(extra), "registered": n_reg, "points": n_pts})
                if best is None or (n_reg, n_pts) > best[0]:
                    best = ((n_reg, n_pts), parsed, out)
                if n_reg >= max(3, math.ceil(WEAK_REGISTRATION_SHARE * n_input)):
                    break      # registered enough of the capture: no retry
            if best is None:
                for k in range(len(MAPPER_ATTEMPTS)):
                    shutil.rmtree(ws / f"sparse_full_try{k}", ignore_errors=True)
                if last_error is not None:
                    raise last_error
                raise RuntimeError("mapper produced no valid model across all attempts")
            final = ws / "sparse_full"
            shutil.rmtree(final, ignore_errors=True)
            os.replace(best[2], final)
            for k in range(len(MAPPER_ATTEMPTS)):
                shutil.rmtree(ws / f"sparse_full_try{k}", ignore_errors=True)
            return best[1]

        info: Dict[str, object] = {
            "prior_images": len(prior["images"]) if prior else 0,
            "new_images": sorted(evidence_id_by_name[n] for n in new_names),
            "prior_registered": len(prior["registered"]) if prior else 0,
            "colmap_version": self._get_colmap_version(),
            "seed": 0,
            "deterministic": is_det,
        }
        chosen_dir: Path
        incremental_ok = True
        result: ReconstructionResult

        if prior is None:
            timed("extract_match", lambda: extract_and_match(only_new=False))
            result, dirs, ref = timed("mapper", full_mapper)
            chosen_dir = ws / "sparse_full" / ref
            incremental_ok = len(dirs) == 1        # a merged multi-model result cannot be extended faithfully
            info.update(mode="full", reason=("no usable prior COLMAP state" if self.session.committed_manifest() is None
                                             else "prior state unusable (settings changed, evidence removed, or not extendable)"))
            # Fresh run left photographs unplaced: offer them to the finished single model and keep the candidate
            # only when verify_leftover_candidate accepts it (recorded either way).
            if incremental_ok and len(result.camera_poses) < n_input:
                cand_result, cand_dir, leftover_facts = timed(
                    "leftover_registration",
                    lambda: self._register_leftovers(
                        ws=ws, db_path=db_path, image_dir=image_dir, model_dir=chosen_dir,
                        baseline=result, evidence_id_by_name=evidence_id_by_name, n_input=n_input,
                        env=env, pinned=pinned,
                        ba_pinned=(["--BundleAdjustment.refine_focal_length", "0", "--BundleAdjustment.refine_extra_params", "0"]
                                   if trusted is not None else []), run=run),
                )
                info["leftover_registration"] = leftover_facts
                if cand_result is not None and cand_dir is not None:
                    result, chosen_dir = cand_result, cand_dir
        else:
            if new_names:
                timed("extract_match", lambda: extract_and_match(only_new=True))
            prior_model = ws / prior["model_dir"]
            pending = [n for n in by_name if n not in set(prior["registered"])]
            if not pending:
                # nothing new and nothing waiting: the committed model already covers every photograph
                result = self._parse_model_dir(prior_model, evidence_id_by_name, n_input, env)
                chosen_dir = prior_model
                info.update(mode="reused", reason="no new or waiting photographs")
            else:
                inc_result = None
                try:
                    inc_root = ws / "inc"
                    shutil.rmtree(inc_root, ignore_errors=True)
                    (inc_root / "registered").mkdir(parents=True)
                    (inc_root / "triangulated").mkdir()
                    (inc_root / "adjusted").mkdir()
                    timed("image_registrator", lambda: run("image_registrator", [
                        "--database_path", str(db_path), "--input_path", str(prior_model),
                        "--output_path", str(inc_root / "registered"), *pinned]))
                    # image_registrator places cameras but adds no structure: triangulate the new
                    # photographs' tracks while KEEPING the established points (--clear_points 0)
                    timed("point_triangulator", lambda: run("point_triangulator", [
                        "--database_path", str(db_path), "--image_path", str(image_dir),
                        "--input_path", str(inc_root / "registered"),
                        "--output_path", str(inc_root / "triangulated"), "--clear_points", "0"]))
                    timed("bundle_adjuster", lambda: run("bundle_adjuster", [
                        "--input_path", str(inc_root / "triangulated"), "--output_path", str(inc_root / "adjusted"),
                        *(["--BundleAdjustment.refine_focal_length", "0", "--BundleAdjustment.refine_extra_params", "0"]
                          if trusted is not None else [])]))
                    inc_result = self._parse_model_dir(inc_root / "adjusted", evidence_id_by_name, n_input, env)
                    if inc_result.registration_status == "failed":
                        info["incremental_error"] = "incremental model has no points"
                        inc_result = None
                except ReconstructionStepError as exc:
                    info["incremental_error"] = f"{exc.step}: {str(exc).splitlines()[0]}"
                    inc_result = None

                n_inc = len(inc_result.camera_poses) if inc_result is not None else None
                info["incremental_registered"] = n_inc
                info["incremental_points"] = len(inc_result.points) if inc_result is not None else None
                arbiter = self.candidate_arbiter
                inc_assess = None
                if arbiter is not None and inc_result is not None:
                    try:
                        inc_assess = arbiter.assess(inc_result, "incremental")
                    except Exception as exc:  # noqa: BLE001 -- fall back to the registration-count rule, recorded
                        info["arbiter_error"] = f"{type(exc).__name__}: {exc}"[:300]
                        arbiter = None
                # A full rebuild is worth its cost when photographs remain unplaced OR the incremental
                # candidate is not a clean evolution of the world (a drifted / lossy model can place every photo).
                need_full = (inc_result is None or n_inc is None or n_inc < n_input
                             or (inc_assess is not None and inc_assess["verdict"] != "ACCEPT"))
                full = None
                if need_full:
                    # cheap: features and matches are already in the database
                    full = timed("mapper", full_mapper)
                    info["full_registered"] = len(full[0].camera_poses)
                    info["full_points"] = len(full[0].points)
                verdict = None
                if arbiter is not None and inc_result is not None and full is not None:
                    try:
                        full_assess = arbiter.assess(full[0], "full")
                        verdict = arbiter.choose(inc_assess, full_assess)
                        info["arbitration"] = {"incremental": inc_assess, "full": full_assess, **verdict}
                    except Exception as exc:  # noqa: BLE001
                        info["arbiter_error"] = f"{type(exc).__name__}: {exc}"[:300]
                if verdict is not None:
                    use_incremental = verdict["choice"] == "incremental"
                else:  # no world-level evaluation available: the historical registration-count rule
                    use_incremental = (inc_result is not None and n_inc is not None
                                       and (full is None or len(full[0].camera_poses) <= n_inc))
                if use_incremental:
                    assert inc_result is not None
                    result, chosen_dir = inc_result, ws / "inc" / "adjusted"
                    info.update(mode="incremental", reason=(
                        "every photograph registered" if full is None else
                        verdict["why"] if verdict is not None else
                        "a full rebuild registered no more photographs, so the established model was kept"))
                else:
                    assert full is not None
                    result, dirs, ref = full
                    chosen_dir = ws / "sparse_full" / ref
                    incremental_ok = len(dirs) == 1
                    info.update(mode="full", reason=(
                        "incremental registration failed" if inc_result is None else
                        verdict["why"] if verdict is not None else
                        f"a full rebuild registered more photographs ({len(result.camera_poses)} vs {n_inc})"))

        # canonical layout: the chosen model becomes sparse/0 (dense continuation and the next run read it)
        canonical = ws / "sparse" / "0"
        if chosen_dir.resolve() != canonical.resolve():
            staged = ws / "_chosen"
            shutil.rmtree(staged, ignore_errors=True)
            shutil.copytree(chosen_dir, staged)
            shutil.rmtree(ws / "sparse", ignore_errors=True)
            (ws / "sparse").mkdir()
            os.replace(staged, canonical)
        for scratch in ("inc", "sparse_full", "leftover", "new_images.txt"):
            p = ws / scratch
            shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)

        name_by_eid = {eid: n for n, eid in evidence_id_by_name.items()}
        registered_names = sorted(name_by_eid[p.evidence_id] for p in result.camera_poses if p.evidence_id in name_by_eid)
        # Incremental / reused runs keep COLMAP's coordinate frame; a full re-solve starts a new one
        # (the geometry can still agree -- world_delta.camera_consistency measures that frame-independently).
        info["frame"] = "preserved" if info.get("mode") in ("incremental", "reused") else "re-solved"
        if mapper_attempts_log:
            info["mapper_attempts"] = [dict(a) for a in mapper_attempts_log]
        if self.sift_fallback:
            info["sift_fallback"] = self.sift_fallback
        if self.matching_fallback:
            info["matching_fallback"] = self.matching_fallback
        info["registered_total"] = len(registered_names)
        info["unregistered"] = sorted(evidence_id_by_name[n] for n in by_name if n not in set(registered_names))
        info["seconds"] = dict(timings, total=round(time.time() - t_start, 2))
        self.session.write_manifest({
            "signature": signature, "images": evidence_id_by_name, "registered": registered_names,
            "model_dir": "sparse/0", "incremental_ok": incremental_ok, "info": info,
            "deterministic": is_det, "seed": 0, "colmap_version": info["colmap_version"],
        })
        self.last_run_info = info
        self.session.last_run_info = info

        if not self.dense_mvs:
            return result
        return self._continue_dense(workspace=ws, image_dir=image_dir, sparse_result=result,
                                    evidence_id_by_name=evidence_id_by_name)

    def _register_leftovers(self, *, ws: Path, db_path: Path, image_dir: Path, model_dir: Path,
                            baseline: ReconstructionResult, evidence_id_by_name: dict[str, str],
                            n_input: int, env: dict[str, str], pinned: list[str], ba_pinned: list[str],
                            run) -> tuple[ReconstructionResult | None, Path | None, dict]:
        """Offer the photographs the mapper left unplaced to its finished model.

        image_registrator places cameras from 2D-3D correspondences against the existing model,
        point_triangulator adds their structure while keeping the established points (--clear_points 0),
        and bundle_adjuster refines the merged model. The candidate is put through
        verify_leftover_candidate; anything short of a verified improvement returns (None, None, facts)
        so the caller keeps the mapper's model unchanged, with the attempt recorded.
        """
        facts: dict[str, object] = {"status": "attempted", "baseline_registered": len(baseline.camera_poses),
                                    "input": n_input}
        if not any((model_dir / n).is_file() for n in ("images.txt", "images.bin")):
            facts.update(status="failed", error=f"model directory has no readable model files: {model_dir}")
            return None, None, facts
        inc_root = ws / "leftover"
        shutil.rmtree(inc_root, ignore_errors=True)
        (inc_root / "registered").mkdir(parents=True)
        (inc_root / "triangulated").mkdir()
        (inc_root / "adjusted").mkdir()
        try:
            run("image_registrator", ["--database_path", str(db_path), "--input_path", str(model_dir),
                                      "--output_path", str(inc_root / "registered"), *pinned])
            run("point_triangulator", ["--database_path", str(db_path), "--image_path", str(image_dir),
                                       "--input_path", str(inc_root / "registered"),
                                       "--output_path", str(inc_root / "triangulated"), "--clear_points", "0"])
            run("bundle_adjuster", ["--input_path", str(inc_root / "triangulated"),
                                    "--output_path", str(inc_root / "adjusted"), *ba_pinned])
            candidate = self._parse_model_dir(inc_root / "adjusted", evidence_id_by_name, n_input, env)
        except ReconstructionStepError as exc:
            details = str(exc).splitlines()
            facts.update(status="failed", error=f"{exc.step}: {details[0] if details else type(exc).__name__}")
            shutil.rmtree(inc_root, ignore_errors=True)
            return None, None, facts
        except (OSError, ValueError) as exc:
            # a malformed candidate model must not lose the mapper's valid result
            facts.update(status="failed", error=f"candidate model unreadable: {type(exc).__name__}: {exc}")
            shutil.rmtree(inc_root, ignore_errors=True)
            return None, None, facts
        verdict = verify_leftover_candidate(baseline, candidate)
        facts.update(status="accepted" if verdict["accepted"] else "rejected", **verdict)
        if not verdict["accepted"]:
            shutil.rmtree(inc_root, ignore_errors=True)
            return None, None, facts
        return candidate, inc_root / "adjusted", facts

    def _continue_dense(self, *, workspace: Path, image_dir: Path,
                        sparse_result: ReconstructionResult,
                        evidence_id_by_name: Dict[str, str]) -> ReconstructionResult:
        """Continue the mapper's sparse model through the canonical dense
        chain IN THE SAME WORKSPACE and attach the fused cloud to the
        result. Honesty rules:

        - the binary must PROBE dense-capable first (a COLMAP on PATH
          proves nothing about the build) -- refusal happens BEFORE any
          sparse/dense compute is spent;
        - the sub-model continued is the mapper's reference model (the
          one whose points won the merge reference, or the sole model);
        - fused provenance is the REGISTERED evidence ids (only cameras
          the sparse model actually solved contribute images to the
          dense rectification);
        - a dense failure propagates -- a broken dense chain never
          degrades into a sparse-only success.
        """
        from reconstruction.backend.dense_output import parse_fused_ply

        # Capability was already probed at the top of reconstruct()
        # (before any compute); this continuation assumes it.
        from reconstruction.dense_pipeline import DenseMVSUnavailableError, run_dense_mvs

        # The sub-model to continue: the mapper's most complete model.
        # The workspace layout is <ws>/sparse/<n> after model_converter
        # (TXT in place); pick by point count via the parsed results.
        sparse_dir = workspace / "sparse"
        model_dirs = _collect_submodels(sparse_dir, None)
        # Map evidence ids -> registered model names for provenance.
        registered_ids = [pose.evidence_id for pose in sparse_result.camera_poses]

        # Reference model = the sub-model with the most points (same
        # criterion the merge uses); with a single model it's that one.
        reference_dir = None
        best = -1
        for d in model_dirs:
            pts_file = d / "points3D.txt"
            n = sum(1 for line in pts_file.read_text().splitlines()
                    if line.strip() and not line.startswith("#")) if pts_file.is_file() else 0
            if n > best:
                best, reference_dir = n, d
        if reference_dir is None:
            raise DenseMVSUnavailableError(
                "no sparse sub-model directory found to continue into "
                f"dense MVS (looked under {sparse_dir})"
            )

        run = run_dense_mvs(
            image_dir=image_dir,
            sparse_model_dir=reference_dir,
            workspace=workspace,
            binary=self._colmap_binary,
            # Dense stereo honors the same GPU decision as sparse (including
            # auto-detection when self._config.use_gpu is None); the CPU
            # Windows build must not be handed use_gpu=1.
            use_gpu=self._gpu_flag() == "1",
        )

        fused_bytes = Path(run.fused_ply_path).read_bytes()
        dense_points, parse_facts = parse_fused_ply(
            fused_bytes,
            source_evidence_ids=sorted(set(registered_ids)),
            return_facts=True,
        )

        report = run.to_dict()
        report["sparse_model"] = reference_dir.name
        report["source_evidence_ids"] = sorted(set(registered_ids))
        report["parse_facts"] = parse_facts

        # Persist BEFORE the workspace dies: ingest through the
        # canonical chain so the cloud becomes a content-addressed,
        # traceable artifact instead of an orphaned file in a temp dir
        # that this method's caller is about to delete. Refusal (not
        # fallback) when the cloud would be untraceable.
        if self.artifact_store is not None:
            from reconstruction.dense_ingest import ingest_fused_ply
            from world_ir.artifact_store import ArtifactStore
            if not isinstance(self.artifact_store, ArtifactStore):
                raise TypeError(
                    "artifact_store must be a world_ir.artifact_store."
                    "ArtifactStore (canonical content-addressed store), "
                    f"got {type(self.artifact_store).__name__}"
                )
            geometry = ingest_fused_ply(
                fused_bytes,
                artifact_store=self.artifact_store,
                source_evidence_ids=sorted(set(registered_ids)),
            )
            report["artifact_uri"] = geometry.data_uri
            report["artifact_sha256"] = geometry.data_hash
            report["artifact_vertex_count"] = geometry.vertex_count
            report["provenance"] = geometry.provenance.value
        else:
            report["artifact"] = (
                "NOT PERSISTED -- no artifact_store configured; the "
                "parsed cloud travels on dense_points but the workspace "
                "(and fused.ply) is deleted with it"
            )

        return ReconstructionResult(
            points=sparse_result.points,
            camera_poses=sparse_result.camera_poses,
            registration_status=sparse_result.registration_status,
            merge_report=sparse_result.merge_report,
            dense_points=dense_points,
            dense_report=report,
        )
