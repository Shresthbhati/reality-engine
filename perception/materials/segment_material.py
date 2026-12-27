"""Material class per surface from a semantic segmenter run on the source photos.

A semantic segmenter names things, not materials. Only a class that names its material by definition becomes one
(``MATERIAL_OF``); ``wall``, ``floor``, ``building`` and the like leave the material unknown. The segmenter's post
processed output carries no per-pixel confidence, so none is recorded: ``agreement`` is only the share of projected
samples that carry the winning class. Roughness and metalness cannot be read from a photo and stay unknown.

Stored in ``entity.extra_fields["attributes"]``, which the GLB exporter already writes to the node extras.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from perception.materials.surface_appearance import (
    PlanarSurface,
    SurfaceView,
    _observe_surface,
    _plane_frame,
    _texel_grid,
)

#: environment variable naming the segmenter the pipeline runs; unset = no model is loaded
ENV_SEGMENTER = "REALITY_MATERIAL_SEGMENTER"
#: the semantic segmenter in ``hub_models`` whose weights are cleared for use outside developer mode
DEFAULT_SEGMENTER = "oneformer_ade"

#: ADE20K class (first synonym) -> material, only where the class names the material
MATERIAL_OF = {
    "windowpane": "glass", "mirror": "glass",
    "grass": "vegetation", "tree": "vegetation", "plant": "vegetation", "palm": "vegetation",
    "earth": "soil", "sand": "sand", "rock": "stone",
    "water": "water", "sea": "water", "river": "water", "lake": "water",
}

#: class id map (H, W) over one photo, and id -> class name
LabelMap = tuple[np.ndarray, dict[int, str]]

#: the one-GPU lock folder (`mkdir` fails while another run holds it; spec S.2 rule 5)
GPU_LOCK_DIR = Path.home() / ".reality_engine" / "gpu.lock"


@contextmanager
def _gpu_lock():
    """Hold the shared GPU lock for the model run; released on success and on failure. Never steals a held lock."""
    GPU_LOCK_DIR.parent.mkdir(parents=True, exist_ok=True)
    try:
        GPU_LOCK_DIR.mkdir()
    except FileExistsError as exc:
        raise RuntimeError(f"GPU lock held ({GPU_LOCK_DIR}): another run owns the GPU; segmentation not started") from exc
    try:
        yield GPU_LOCK_DIR
    finally:
        try:
            GPU_LOCK_DIR.rmdir()
        except OSError:
            pass  # the empty folder we made; a foreign file inside it is not ours to remove

_STATED_BY_A_PERSON = {"user_stated", "user_confirmed", "user", "measured"}


def segment_views(views: Sequence[SurfaceView], model_key: str = DEFAULT_SEGMENTER) -> tuple[dict[str, LabelMap], str]:
    """(view_id -> label map, "repo@revision"). Raises when the weights are absent or their licence is not cleared."""
    from PIL import Image

    from engine.multiengine import hub_models

    spec = hub_models._spec(model_key)
    if spec.task not in ("semantic", "oneformer"):
        raise ValueError(f"{model_key} is a {spec.task} model, not a semantic segmenter")
    loaded = hub_models.load(model_key)
    maps: dict[str, LabelMap] = {}
    for view in views:
        out = hub_models.infer(model_key, loaded, [Image.fromarray(np.asarray(view.image_rgb)[..., :3])])
        seg = out["segmentation"]
        maps[view.view_id] = (seg, dict(zip((int(i) for i in np.unique(seg)), out["labels"])))
    return maps, f"{spec.repo}@{spec.revision}"


def label_surface(surface: PlanarSurface, views: Sequence[SurfaceView], label_maps: dict[str, LabelMap]) -> dict | None:
    """Winning semantic class over the surface's visible samples, or None when no labelled photo saw it."""
    seen = [v for v in views if v.view_id in label_maps]
    frame = _plane_frame(surface)
    grid = _texel_grid(frame, 0.0, 64)
    # sampling an image of its own pixel coordinates gives back where each texel lands, with the same visibility tests
    coords = [np.stack(np.meshgrid(np.arange(v.image_rgb.shape[1]) + 0.5, np.arange(v.image_rgb.shape[0]) + 0.5), -1)
              for v in seen]
    votes: dict[str, float] = {}
    voters, n_samples = set(), 0
    for ob in _observe_surface(surface, frame, grid, seen, coords, cos_min=0.2):
        view = seen[ob.view_idx]
        seg, names = label_maps[view.view_id]
        h, w = view.image_rgb.shape[:2]
        if seg.shape != (h, w):
            raise ValueError(f"{view.view_id}: label map {seg.shape} does not match the photo {(h, w)}")
        ids = seg[ob.lin[:, 1].astype(int).clip(0, h - 1), ob.lin[:, 0].astype(int).clip(0, w - 1)]
        for i in np.unique(ids):
            name = names[int(i)].split(",")[0].split(";")[0].strip().lower()
            votes[name] = votes.get(name, 0.0) + float(ob.weight[ids == i].sum())
        voters.add(view.view_id)
        n_samples += len(ids)
    if not votes:
        return None
    top = max(votes, key=lambda k: votes[k])
    return {"semantic_class": top, "agreement": round(votes[top] / sum(votes.values()), 3),
            "n_samples": n_samples, "views": sorted(voters)}


def attach_surface_material(entity, label: dict | None, *, source: str, occlusion_tested: bool) -> dict:
    """Write material / roughness / metalness attributes. What a person stated is never overwritten."""
    fields = dict(entity.extra_fields or {})
    attributes = dict(fields.get("attributes") or {})
    material = None
    if label and label["agreement"] > 0.5:            # a rule, not a confidence: the class must win outright
        material = MATERIAL_OF.get(label["semantic_class"])
    record = {"value": material, "basis": "predicted" if material else "unknown", "source": source,
              "occlusion": "tested" if occlusion_tested else "not_tested", **(label or {})}
    for name, value in (("material", record), ("roughness", {"value": None, "basis": "unknown"}),
                        ("metalness", {"value": None, "basis": "unknown"})):
        if (attributes.get(name) or {}).get("basis") not in _STATED_BY_A_PERSON:
            attributes[name] = value
    fields["attributes"] = attributes
    entity.extra_fields = fields
    return attributes["material"]


def attach_surface_materials(surfaces: Sequence[PlanarSurface], entities: dict[str, object],
                             views: Sequence[SurfaceView], *, model_key: str | None = None) -> dict:
    """Segment the photos and label every surface. ``entities`` maps surface_id -> entity."""
    model_key = model_key or os.environ.get(ENV_SEGMENTER) or DEFAULT_SEGMENTER
    with _gpu_lock():                                # a learned model runs: the shared GPU lock (S.2 rule 5)
        label_maps, source = segment_views(views, model_key)
        with_depth = all(v.depth_z is not None for v in views)
        named = 0
        for surface in surfaces:
            entity = entities.get(surface.surface_id)
            if entity is None:
                continue
            label = label_surface(surface, views, label_maps)
            named += attach_surface_material(entity, label, source=source, occlusion_tested=with_depth)["value"] is not None
        return {"available": True, "model": source, "surfaces": len(surfaces), "with_material": named}
