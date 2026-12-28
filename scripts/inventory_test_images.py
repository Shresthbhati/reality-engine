"""Read-only inventory of the real `test images` room capture.

Writes a machine-readable manifest with sha256, dimensions, EXIF, duplicate/near-duplicate
evidence, visual similarity to neighbouring views, and explicit missing/unreliable metadata.
Never moves, renames or modifies any original image.

    python scripts/inventory_test_images.py --folder "test images" --out test_images_manifest.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ExifTags

TIMESTAMP_RE = re.compile(r"(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})")


def _exif_dict(im: Image.Image) -> dict[str, Any]:
    raw = im.getexif()
    out: dict[str, Any] = {}
    for k, v in raw.items():
        out[ExifTags.TAGS.get(k, str(k))] = str(v)
    # EXIF sub-IFD (DateTimeOriginal, exposure, GPS) lives in IFD Exif / GPSInfo
    for ifd_id, label in ((0x8769, "ExifIFD"), (0x8825, "GPSInfo")):
        try:
            sub = raw.get_ifd(ifd_id)
        except Exception:  # noqa: BLE001 -- absent IFD
            continue
        if sub:
            out[label] = {ExifTags.TAGS.get(k, str(k)): str(v) for k, v in sub.items()}
    return out


def _thumb(im: Image.Image) -> np.ndarray:
    g = im.convert("RGB").resize((32, 32), Image.Resampling.BILINEAR)
    return np.asarray(g, dtype=np.float32)


def _dhash(im: Image.Image) -> str:
    g = im.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    a = np.asarray(g, dtype=np.float32)
    bits = a[:, 1:] > a[:, :-1]
    return "".join("1" if b else "0" for b in bits.ravel())


def inventory(folder: Path) -> dict[str, Any]:
    files = sorted(p for p in folder.rglob("*") if p.is_file())
    records: list[dict[str, Any]] = []
    thumbs: dict[str, np.ndarray] = {}
    hashes: dict[str, str] = {}
    dh: dict[str, str] = {}
    for p in files:
        rel = p.relative_to(folder).as_posix()
        data = p.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        rec: dict[str, Any] = {
            "relative_path": rel,
            "sha256": sha,
            "size_bytes": len(data),
            "format": None,
            "width": None,
            "height": None,
            "mode": None,
            "exif": {},
            "jpeg_quantization_tables": None,
            "capture_group": None,
            "classification": "unreadable",
            "classification_confidence": None,
            "classification_basis": None,
            "missing_or_unreliable_metadata": [],
        }
        try:
            with Image.open(p) as im:
                im.load()  # verifies full decode, not just header
                rec["format"] = im.format
                rec["width"], rec["height"] = im.size
                rec["mode"] = im.mode
                rec["exif"] = _exif_dict(im)
                rec["jpeg_quantization_tables"] = len(im.quantization) if getattr(im, "quantization", None) else None
                rec["classification"] = "image_decoded"
                thumbs[rel] = _thumb(im)
                dh[rel] = _dhash(im)
                hashes[rel] = sha
        except Exception as exc:  # noqa: BLE001 -- corrupt file is recorded with exact reason
            rec["classification"] = "corrupt_or_unreadable"
            rec["classification_confidence"] = "certain"
            rec["classification_basis"] = f"{type(exc).__name__}: {exc}"
            rec["missing_or_unreliable_metadata"].append("decode_failed")
        m = TIMESTAMP_RE.search(p.name)
        rec["capture_group"] = f"capture_{m.group(1)}" if m else "capture_unknown"
        rec["camera_info"] = rec["exif"].get("Model") or None
        rec["capture_timestamp"] = (
            rec["exif"].get("ExifIFD", {}).get("DateTimeOriginal")
            or rec["exif"].get("DateTime")
            or (m.group(1) if m else None)
        )
        rec["timestamp_source"] = "filename" if m and not rec["exif"] else ("exif" if rec["exif"] else "none")
        if not rec["exif"]:
            rec["missing_or_unreliable_metadata"].extend(["exif_stripped", "camera_make_model_unknown",
                                                          "focal_length_unknown", "gps_unknown", "metre_scale_unknown"])
        records.append(rec)

    # Duplicate / near-duplicate groups.
    by_sha: dict[str, list[str]] = defaultdict(list)
    for rel, sha in hashes.items():
        by_sha[sha].append(rel)
    near_duplicates: list[dict[str, Any]] = []
    rels = sorted(dh)
    for i, a in enumerate(rels):
        for b in rels[i + 1:]:
            dist = sum(x != y for x, y in zip(dh[a], dh[b]))
            if dist <= 5:
                near_duplicates.append({"a": a, "b": b, "dhash_hamming": dist})

    # Visual similarity inside the decoded set (evidence for one multi-view session).
    sim_pairs = []
    for i, a in enumerate(rels):
        for b in rels[i + 1:]:
            sim_pairs.append((float(np.abs(thumbs[a] - thumbs[b]).mean()), a, b))
    sim_pairs.sort()
    nearest = {}
    for d, a, b in sim_pairs:
        nearest.setdefault(a, {"nearest_neighbour": b, "mean_abs_rgb_32px": round(d, 3)})
        nearest.setdefault(b, {"nearest_neighbour": a, "mean_abs_rgb_32px": round(d, 3)})
    for rec in records:
        if rec["relative_path"] in nearest:
            rec["visual_similarity"] = nearest[rec["relative_path"]]

    groups = Counter(r["capture_group"] for r in records)
    formats = Counter(r["format"] for r in records)
    dimensions = Counter((r["width"], r["height"]) for r in records)
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "generator": "scripts/inventory_test_images.py",
        "folder": str(folder.resolve()),
        "original_images_modified": False,
        "counts": {
            "files": len(records), "subfolders": len({p.parent.relative_to(folder).as_posix()
                                                     for p in files if p.parent != folder}),
            "decoded": sum(1 for r in records if r["classification"] == "image_decoded"),
            "corrupt_or_unreadable": sum(1 for r in records if r["classification"] == "corrupt_or_unreadable"),
            "duplicate_sha256_groups": sum(1 for v in by_sha.values() if len(v) > 1),
            "near_duplicate_dhash_pairs_le5": len(near_duplicates),
            "with_exif": sum(1 for r in records if r["exif"]),
        },
        "formats": dict(formats),
        "dimensions": {f"{w}x{h}": n for (w, h), n in dimensions.items()},
        "capture_groups": dict(groups),
        "size_bytes": {"min": min((r["size_bytes"] for r in records), default=None),
                       "max": max((r["size_bytes"] for r in records), default=None),
                       "total": sum(r["size_bytes"] for r in records)},
        "duplicate_sha256_groups": [v for v in by_sha.values() if len(v) > 1],
        "near_duplicate_dhash_pairs": near_duplicates,
        "dataset_classification": {
            "classification": "real_room_photographs",
            "classification_confidence": "high_visual_low_metadata",
            "classification_basis": (
                "Manual visual inspection of photo_1_2026-12-25_14-23-00.jpg and "
                "photo_25_2026-12-25_14-23-00.jpg shows a real furnished bedroom (wardrobe with "
                "mirror, curtain, ceiling, bed, laptop, personal photographs), not a synthetic render. "
                "EXIF is stripped from all images, so device, focal length, GPS and capture time are "
                "unverified beyond the shared filename timestamp token."
            ),
            "capture_session_hypothesis": (
                "All 51 filenames share one timestamp token 2026-12-25_14-23-00 and identical "
                "dimensions; grouped as one provisional capture session pending geometric verification "
                "of overlap by COLMAP/SIFT. No surveyed dimensions or scale anchor exist."
            ),
        },
        "images": records,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--folder", type=Path, default=Path("test images"))
    ap.add_argument("--out", type=Path, default=Path("test_images_manifest.json"))
    args = ap.parse_args()
    result = inventory(args.folder)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "images"}, indent=2))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
