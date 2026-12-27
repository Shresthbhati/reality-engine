"""TripoSR: one photo of one object -> a generated mesh (code and weights MIT).

The mesh is GENERATED, not measured: unseen sides are invented and it has no metric scale. It is written beside a
``<mesh name>.json`` record saying so and must never enter the observation/evidence pipeline.

    python -m engine.multiengine.image_to_3d_triposr photo.png out.glb

A photo without a transparent background is cut out with SAM 2: the object must cover the centre of the frame.
The code is not vendored: clone it once, at the pinned commit, to ``~/.reality_engine/third_party/TripoSR``
(``REALITY_TRIPOSR_DIR`` overrides).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time
import types
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from engine.hardware.model_gate import require_allowed

CODE_COMMIT = "107cefdc244c39106fa830359024f6a2f1c78871"
WEIGHTS = "stabilityai/TripoSR"
REVISION = "5b521936b01fbe1890f6f9baed0254ab6351c04a"
#: the image encoder's shape file, which the upstream code asks Hugging Face for by name
ENCODER_CONFIG = ("facebook/dino-vitb16", "config.json")
_PACKAGES = ("einops", "omegaconf", "mcubes", "trimesh", "transformers", "torch")
_ALLOWED_IMAGE_FORMATS = ("PNG", "JPEG", "WEBP")
_MAX_IMAGE_PIXELS = 40_000_000


def code_dir() -> Path:
    default = Path.home() / ".reality_engine" / "third_party" / "TripoSR"
    return Path(os.environ.get("REALITY_TRIPOSR_DIR") or default)


def missing() -> list[str]:
    """What is absent for a run; empty means code, packages and weights are all here."""
    from huggingface_hub import try_to_load_from_cache

    out = [f"python package {p}" for p in _PACKAGES if importlib.util.find_spec(p) is None]
    if not (code_dir() / "tsr" / "system.py").is_file():
        out.append(f"TripoSR code at {code_dir()}")
    elif _code_commit() != CODE_COMMIT:
        out.append(f"TripoSR code at commit {CODE_COMMIT} ({code_dir()} is at {_code_commit() or 'no git commit'})")
    if not isinstance(try_to_load_from_cache(*ENCODER_CONFIG), str):
        out.append(f"file {ENCODER_CONFIG[0]}/{ENCODER_CONFIG[1]}")
    for name in ("config.yaml", "model.ckpt"):
        if not isinstance(try_to_load_from_cache(WEIGHTS, name, revision=REVISION), str):
            out.append(f"weights {WEIGHTS}/{name}")
    return out


def _matte(tree: dict) -> None:
    """Without a material, glTF viewers draw the mesh as bare metal."""
    tree["materials"] = [{"pbrMetallicRoughness": {"metallicFactor": 0.0, "roughnessFactor": 1.0}}]
    for mesh in tree["meshes"]:
        for primitive in mesh["primitives"]:
            primitive["material"] = 0


def export(mesh, out_path: Path) -> None:
    """Write ``mesh``. glTF reads vertex colours as linear light, so they are converted from sRGB for it."""
    if out_path.suffix.lower() not in (".glb", ".gltf"):
        mesh.export(out_path)
        return
    colours = mesh.visual.vertex_colors.astype(np.float32) / 255.0
    rgb = colours[:, :3]
    colours[:, :3] = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    mesh.visual.vertex_colors = (colours * 255).round().astype(np.uint8)
    mesh.export(out_path, tree_postprocessor=_matte)


def _code_commit() -> str:
    git = ["git", "-C", str(code_dir()), "rev-parse", "HEAD"]
    return subprocess.run(git, capture_output=True, text=True, check=False).stdout.strip()


def prepare(image: Image.Image, foreground_ratio: float = 0.85) -> Image.Image:
    """Centre the cut-out object on grey, as TripoSR was trained. Raises when there is no cut-out."""
    rgba = image.convert("RGBA")
    box = rgba.getchannel("A").getbbox()
    if box is None or rgba.getchannel("A").getextrema()[0] == 255:
        raise ValueError("the image needs a transparent background around one object")
    fg = np.asarray(rgba.crop(box), np.float32) / 255.0
    side = int(max(fg.shape[:2]) / foreground_ratio)
    canvas = np.full((side, side, 3), 0.5, np.float32)
    top, left = (side - fg.shape[0]) // 2, (side - fg.shape[1]) // 2
    alpha = fg[..., 3:]
    region = canvas[top : top + fg.shape[0], left : left + fg.shape[1]]
    region[:] = fg[..., :3] * alpha + region * (1 - alpha)
    return Image.fromarray((canvas * 255).round().astype(np.uint8))


def cut_out(image: Image.Image) -> Image.Image:
    """``image`` with everything but its main object transparent; unchanged when it already has a cut-out."""
    rgba = image.convert("RGBA")
    if rgba.getchannel("A").getextrema()[0] < 255:
        return rgba
    from perception.segmentation.sam2_box_prompter import Sam2BoxPrompter

    w, h = rgba.size
    sam = Sam2BoxPrompter()
    try:
        # ponytail: the largest reading of what is at the centre; let the user click when this picks the wrong thing
        masks = sam.masks_at_point(rgba.convert("RGB"), w / 2, h / 2)
    finally:
        sam.unload()
    # a "mask" over nearly the whole frame is the background, not the object
    mask = max((m for m in masks if m.any() and m.mean() < 0.9), key=lambda m: m.sum(), default=None)
    if mask is None:
        raise ValueError("no object found: use a photo of one object against a plain background")
    rgba.putalpha(Image.fromarray(mask.astype(np.uint8) * 255))
    return rgba


def _marching_cubes(volume, level):
    """The ``torchmcubes`` call TripoSR makes (it needs a C++ build), done with PyMCubes."""
    import mcubes
    import torch

    v, f = mcubes.marching_cubes(volume.cpu().numpy(), level)
    # torchmcubes returns (x, y, z) with x along the LAST axis; that reversal also turns the faces outward
    return torch.from_numpy(v[:, ::-1].copy()).float(), torch.from_numpy(f.astype(np.int64))


def _import_tsr():
    """Import the cloned code, standing in for three packages inference does not need."""
    sys.modules.setdefault("torchmcubes", types.SimpleNamespace(marching_cubes=_marching_cubes))
    for unused in ("rembg", "imageio"):  # background removal and video export
        # a stand-in already in sys.modules has no spec, and find_spec raises on it
        if unused not in sys.modules and importlib.util.find_spec(unused) is None:
            sys.modules.setdefault(unused, types.ModuleType(unused))
    if str(code_dir()) not in sys.path:
        sys.path.insert(0, str(code_dir()))
    from tsr.system import TSR

    return TSR


def _load(device: str):
    import torch
    from huggingface_hub import hf_hub_download
    from omegaconf import OmegaConf

    cfg_path = hf_hub_download(WEIGHTS, "config.yaml", revision=REVISION, local_files_only=True)
    ckpt = hf_hub_download(WEIGHTS, "model.ckpt", revision=REVISION, local_files_only=True)
    cfg = OmegaConf.load(cfg_path)
    OmegaConf.resolve(cfg)
    model = _import_tsr()(cfg)
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    model.load_state_dict(_match_vit_names(state, model.state_dict()))
    model.renderer.set_chunk_size(8192)  # bounds VRAM while querying the volume
    return model.to(device).eval()


#: transformers 5 renamed the ViT layers the checkpoint was saved with
_VIT_RENAMES = (
    (".model.encoder.layer.", ".model.layers."),
    (".attention.attention.query.", ".attention.q_proj."),
    (".attention.attention.key.", ".attention.k_proj."),
    (".attention.attention.value.", ".attention.v_proj."),
    (".attention.output.dense.", ".attention.o_proj."),
    (".intermediate.dense.", ".mlp.fc1."),
    (".output.dense.", ".mlp.fc2."),
)


def _match_vit_names(state: dict, expected: dict) -> dict:
    out = {}
    for key, value in state.items():
        if key not in expected and key.startswith("image_tokenizer."):
            for old, new in _VIT_RENAMES:
                key = key.replace(old, new)
        out[key] = value
    return out


def _load_image(image_path: Path) -> Image.Image:
    """Safely open, validate, orient and downscale a PNG, JPEG or WebP photo."""
    try:
        with Image.open(image_path, formats=_ALLOWED_IMAGE_FORMATS) as opened:
            if opened.width * opened.height > _MAX_IMAGE_PIXELS:
                raise ValueError("image exceeds 40 megapixels")
            opened.load()
            photo = ImageOps.exif_transpose(opened).convert("RGBA")
    except Image.DecompressionBombError as exc:
        raise ValueError("image exceeds decompression safety limit") from exc
    except (OSError, SyntaxError) as exc:
        raise ValueError("send a valid PNG, JPEG or WebP image") from exc
    photo.thumbnail((2048, 2048))  # the model sees 512 px; a long thin upload must not allocate gigabytes
    return photo


def generate(image_path: Path, out_path: Path, resolution: int = 256) -> dict:
    """Write the mesh and its record; returns the record. Raises when not allowed, not installed or not a cut-out."""
    require_allowed("triposr")
    absent = missing()
    if absent:
        raise RuntimeError("TripoSR is not installed: " + "; ".join(absent))
    import torch

    photo = _load_image(image_path)
    image = prepare(cut_out(photo))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    model = codes = None
    try:
        model = _load(device)
        with torch.no_grad():
            codes = model([image], device=device)
            mesh = model.extract_mesh(codes, True, resolution=resolution)[0]
    finally:
        model = codes = None
        if device == "cuda":
            torch.cuda.empty_cache()  # leave the card free for reconstruction jobs
    if not len(mesh.faces):
        raise RuntimeError("TripoSR produced an empty mesh")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # TripoSR is z-up facing +x; glTF and most viewers are y-up facing +z
    mesh.vertices = mesh.vertices[:, [1, 2, 0]]
    mesh.metadata.update(provenance="generated", measured=False, metric_scale=False, engine="TripoSR")
    export(mesh, out_path)
    record = {
        "provenance": "generated",
        "measured": False,
        "metric_scale": False,
        "engine": "TripoSR",
        "code_commit": CODE_COMMIT,
        "weights": f"{WEIGHTS}@{REVISION}",
        "source_image": str(image_path),
        "resolution": resolution,
        "vertices": len(mesh.vertices),
        "faces": len(mesh.faces),
        "watertight": bool(mesh.is_watertight),
        "device": device,
        "seconds": round(time.perf_counter() - start, 1),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 2**20) if device == "cuda" else 0,
    }
    out_path.with_name(out_path.name + ".json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("image", type=Path)
    ap.add_argument("out", type=Path, help="mesh file: .glb, .obj, .ply or .stl")
    ap.add_argument("--resolution", type=int, default=256)
    args = ap.parse_args(argv)
    print(json.dumps(generate(args.image, args.out, args.resolution), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
