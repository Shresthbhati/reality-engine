"""Validate a v2 measured-reference dataset before any accuracy claim is made.

Checks schema/typed fields, SI units, positive uncertainties, replicate agreement, SO(3) camera
poses, photo checksums on disk, split separation, dataset version hash and presence of measured
physical truth. Never invents a missing field or treats synthetic data as physical truth.

    python -m benchmarks.measured_rooms.validate_dataset benchmarks/measured_rooms/v2 --report <out.json>
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from benchmarks.measured_rooms import measured_reference as mr


def validate(root: Path, *, require_photos: bool = True) -> dict[str, Any]:
    root = Path(root)
    if not root.is_dir():
        return {"status": "BLOCKED", "root": str(root), "n_references": 0,
                "reason": f"dataset directory does not exist: {root}"}
    files = sorted(root.glob("*.reference.json"))
    if not files:
        return {"status": "BLOCKED", "root": str(root), "n_references": 0,
                "reason": "no *.reference.json measured-reference files found"}
    errors: list[str] = []
    warnings: list[str] = []
    refs: list[mr.MeasuredReference] = []
    room_splits: dict[str, set[str]] = {}
    for path in files:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            ref = mr.from_dict(data)
        except Exception as exc:  # noqa: BLE001 -- keep the real file and reason, never skip silently
            errors.append(f"{path.name}: {type(exc).__name__}: {exc}")
            continue
        refs.append(ref)
        declared = data.get("version")
        computed = mr.dataset_version(data)
        if declared and declared != computed:
            errors.append(f"{path.name}: declared version {declared!r} != content hash {computed[:16]}")
        room_splits.setdefault(ref.room_id, set()).add(ref.split)
        for photo in ref.photos:
            p = root / photo.path
            if not p.is_file():
                if require_photos:
                    errors.append(f"{path.name}: missing photo {photo.path}")
                else:
                    warnings.append(f"{path.name}: photo not present {photo.path}")
            elif hashlib.sha256(p.read_bytes()).hexdigest() != photo.sha256.lower():
                errors.append(f"{path.name}: photo checksum mismatch {photo.path}")
        if ref.split == "blind_holdout" and ref.synthetic:
            errors.append(f"{path.name}: a blind holdout cannot be synthetic")
    for room, splits in room_splits.items():
        if len(splits) > 1:
            errors.append(f"room {room} appears in multiple splits {sorted(splits)}: train/validation/test leakage")
    measured = sum(len(r.measured_dimensions) for r in refs)
    return {
        "status": "OK" if not errors and measured > 0 else "BLOCKED",
        "root": str(root), "n_references": len(refs),
        "n_physical_measurements": measured,
        "synthetic_references": sum(1 for r in refs if r.synthetic),
        "splits": dict(Counter(r.split for r in refs)),
        "errors": errors, "warnings": warnings,
        "reason": None if (not errors and measured > 0) else (
            "; ".join(errors) if errors else "no measured physical ground truth in dataset"
        ),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("root", type=Path)
    ap.add_argument("--report", type=Path, default=None)
    ap.add_argument("--no-require-photos", action="store_true")
    args = ap.parse_args(argv)
    result = validate(args.root, require_photos=not args.no_require_photos)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "OK" else 1


if __name__ == "__main__":
    raise SystemExit(main())
