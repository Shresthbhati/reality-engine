"""Which engines this device can run, and explicit download of the weights the adapters load.

    python -m engine.multiengine.recommend                     # what this device gets
    python -m engine.multiengine.recommend --download depth-01 # fetch one engine's weights

VRAM figures are the catalogue's estimates, not measurements. Nothing downloads unless asked.
"""

from __future__ import annotations

import argparse
from typing import Any

from engine.multiengine.candidates import CANDIDATES
from engine.multiengine.catalogue import CatalogueEntry, get_catalogue

# slot -> (Hugging Face repo the adapter loads, size in MB). Repos checked to exist on 2026-12-25.
DOWNLOADS: dict[str, tuple[str, int]] = {
    "depth-01": ("depth-anything/Depth-Anything-V2-Small-hf", 99),
    "depth-02": ("depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf", 99),
    "det-01": ("IDEA-Research/grounding-dino-tiny", 1382),
    "det-02": ("microsoft/Florence-2-base", 930),
    "det-03": ("google/owlvit-base-patch32", 1228),
    "feat-05": ("facebook/dinov2-base", 693),
}

# Listed by the project owner but not in the 125 slots: no VRAM figure or adapter yet.
# Value: P permissive, N non-commercial, C check the licence before shipping. Some are formats or data, not engines.
EXTRAS: dict[str, str] = {
    "P": "Meshroom, Nerfstudio, Detectron2, CLIP, SigLIP, Open3D, Point Cloud Library, PDAL, Trimesh, Pyrosm, "
         "GDAL, PROJ, MapLibre, CesiumJS, OpenLayers, Leaflet, 3D Tiles, NASADEM, SRTM, USGS elevation, OSRM, Valhalla, GraphHopper, GPX, "
         "IFC, DXF, CityGML, CityJSON, Three.js, WebGL, WebGPU, GLSL, WGSL, glTF, OpenUSD",
    "N": "3D Gaussian Splatting (Inria), Mip-Splatting",
    "C": "OpenDroneMap, NeRF, Hunyuan3D 2.1, SAM 3D Objects, Pixel3D, PartPacker, Stable Fast 3D, HunyuanWorld 1.0, UniRig, "
         "Puppeteer, HY-Motion 1.0, MeshLab, PyMeshLab, CGAL, Blender, OpenStreetMap, Overpass API, osm2pgsql, OSM2World, PostGIS, QGIS, "
         "Copernicus DEM, OpenAerialMap, Mapillary, KartaView, GPSBabel, IfcOpenShell, BlenderBIM, Revit, FreeCAD, Open CASCADE, "
         "Blender Geometry Nodes, Blender Python API",
}


def device_vram_mb() -> int:
    """Total VRAM of GPU 0 in MB, or 0 when torch or CUDA is absent."""
    try:
        import torch

        return torch.cuda.get_device_properties(0).total_memory // 2**20 if torch.cuda.is_available() else 0
    except Exception:  # noqa: BLE001 -- a probe reports, it does not raise
        return 0


def _downloaded(repo: str) -> bool:
    try:
        from huggingface_hub import snapshot_download

        snapshot_download(repo, local_files_only=True)
        return True
    except Exception:  # noqa: BLE001
        return False


def _bucket(e: CatalogueEntry, vram_mb: int) -> str:
    # Cards report a little under their nominal size (a 6 GB card says 6141 MB), so allow 256 MB.
    if (e.hardware_min_vram_mb or 0) > vram_mb + 256:
        return "cpu_only_slow" if e.cpu_supported else "needs_bigger_device"
    if e.slot_id in DOWNLOADS:
        return "downloaded" if _downloaded(DOWNLOADS[e.slot_id][0]) else "download"
    return "has_adapter" if e.adapter_class else "not_connected_yet"


def recommend(vram_mb: int | None = None, commercial_only: bool = False) -> dict[str, Any]:
    vram = device_vram_mb() if vram_mb is None else vram_mb
    out: dict[str, Any] = {"vram_mb": vram, "engines": {k: [] for k in (
        "downloaded", "download", "has_adapter", "not_connected_yet", "cpu_only_slow", "needs_bigger_device")}}
    for e in get_catalogue().find(commercial_viable_only=commercial_only):
        repo, size = DOWNLOADS.get(e.slot_id, (None, None))
        out["engines"][_bucket(e, vram)].append({
            "slot_id": e.slot_id, "name": e.architecture_name, "min_vram_mb": e.hardware_min_vram_mb,
            "commercial_use_ok": e.commercial_use_ok, "repo": repo, "size_mb": size})
    out["unrated_extras"] = [{"name": n, "licence_class": k} for k, v in EXTRAS.items()
                             if k == "P" or not commercial_only for n in v.split(", ")]
    # Never a recommendation: none of these is installed or has an adapter.
    out["registered_not_installed"] = [c.to_dict() for c in CANDIDATES if c.status == "registered" and (c.commercial is True or not commercial_only)]
    return out


def download(slot_id: str) -> str:
    from huggingface_hub import snapshot_download

    if slot_id not in DOWNLOADS:
        raise KeyError(f"{slot_id} has no automatic download; see its source_repository in the catalogue")
    return snapshot_download(DOWNLOADS[slot_id][0])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--vram-mb", type=int, help="pretend the device has this much VRAM")
    p.add_argument("--commercial-only", action="store_true")
    p.add_argument("--download", metavar="SLOT_ID", choices=sorted(DOWNLOADS))
    a = p.parse_args()
    if a.download:
        print(download(a.download))
        return
    r = recommend(a.vram_mb, a.commercial_only)
    print(f"GPU memory: {r['vram_mb']} MB")
    for bucket, items in r["engines"].items():
        print(f"\n{bucket} ({len(items)})")
        for i in items:
            tag = {True: "", False: "  [non-commercial]", None: "  [licence unknown: check before commercial use]"}[i["commercial_use_ok"]]
            size = f"  {i['size_mb']} MB" if i["size_mb"] else ""
            print(f"  {i['slot_id']:<9} {i['name']}{size}{tag}")
    print(f"\nunrated_extras ({len(r['unrated_extras'])}): " + ", ".join(x["name"] for x in r["unrated_extras"]))
    print(f"\nregistered, not installed ({len(r['registered_not_installed'])})")
    for c in r["registered_not_installed"]:
        use = {True: "commercial ok", False: "non-commercial or copyleft", None: "check before commercial use"}[c["commercial"]]
        print(f"  {c['tier']:<12} {c['name']}  [{use}]")


if __name__ == "__main__":
    main()
