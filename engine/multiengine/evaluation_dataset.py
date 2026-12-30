"""Evaluation dataset container, loading, and validation for reconstruction benchmarks.

A dataset is a directory of images plus an optional ``ground_truth.json``.
Images are discovered by extension. Ground truth, when present, must reference
only images that exist in the dataset. Everything is checked on disk; nothing
is fabricated and no missing file is silently ignored.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass
class EvaluationDataset:
    """Container for one evaluation dataset.

    ``images`` holds absolute (or cwd-relative) paths to the image files.
    ``ground_truth`` is the parsed ``ground_truth.json`` document, or None.
    ``metadata`` carries provenance such as the source directory.
    """

    dataset_id: str
    images: list[str]
    ground_truth: dict | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.dataset_id, str) or not self.dataset_id:
            raise ValueError("dataset_id must be a non-empty string")
        if self.images is None:
            object.__setattr__(self, "images", [])
        if self.metadata is None:
            object.__setattr__(self, "metadata", {})


def load_dataset(path: str | Path) -> EvaluationDataset:
    """Load a dataset from a directory.

    The directory must exist, be a directory, and contain at least one image.
    An optional ``ground_truth.json`` is read as the ground truth. The dataset
    id is the directory name unless ground truth names one.
    """
    root = Path(path)
    if not root.exists():
        raise ValueError(f"dataset path does not exist: {root}")
    if not root.is_dir():
        raise ValueError(f"dataset path is not a directory: {root}")

    images = sorted(
        str(p) for p in root.iterdir()
        if p.is_file() and p.suffix.lower() in _IMAGE_EXTENSIONS
    )
    if not images:
        raise ValueError(f"no images found in dataset directory: {root}")

    ground_truth = None
    gt_path = root / "ground_truth.json"
    if gt_path.is_file():
        try:
            ground_truth = json.loads(gt_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"ground_truth.json is unreadable: {exc}") from exc
        if not isinstance(ground_truth, dict):
            raise ValueError("ground_truth.json must contain a JSON object")

    dataset_id = root.name
    if isinstance(ground_truth, dict):
        named = ground_truth.get("dataset_id")
        if isinstance(named, str) and named:
            dataset_id = named

    return EvaluationDataset(
        dataset_id=dataset_id,
        images=images,
        ground_truth=ground_truth,
        metadata={"source_directory": str(root)},
    )


def validate_dataset(dataset: EvaluationDataset) -> EvaluationDataset:
    """Validate dataset integrity.

    Checks that every image path exists on disk and that ground truth (when
    present) references only images in the dataset. Returns the dataset or
    raises ValueError.
    """
    if dataset is None:
        raise ValueError("dataset must not be None")
    if not isinstance(dataset, EvaluationDataset):
        raise ValueError("dataset must be an EvaluationDataset")
    if not dataset.images:
        raise ValueError(f"dataset {dataset.dataset_id!r} has no images")

    missing = [img for img in dataset.images if not Path(img).is_file()]
    if missing:
        raise ValueError(
            f"dataset {dataset.dataset_id!r}: {len(missing)} image(s) missing on disk: "
            + ", ".join(missing[:5])
        )

    if dataset.ground_truth is not None:
        if not isinstance(dataset.ground_truth, dict):
            raise ValueError(f"dataset {dataset.dataset_id!r}: ground truth must be an object")
        gt_images = _collect_ground_truth_image_ids(dataset.ground_truth)
        image_set = {Path(img).name for img in dataset.images}
        unknown = [img for img in gt_images if img not in image_set]
        if unknown:
            raise ValueError(
                f"dataset {dataset.dataset_id!r}: ground truth references unknown image(s): "
                + ", ".join(unknown[:5])
            )

    return dataset


def _collect_ground_truth_image_ids(gt: dict) -> list[str]:
    """Best-effort collection of image identifiers referenced by ground truth."""
    ids: list[str] = []
    images = gt.get("images")
    if isinstance(images, list):
        for item in images:
            if isinstance(item, dict):
                for key in ("image_id", "image", "path", "id"):
                    value = item.get(key)
                    if isinstance(value, str):
                        ids.append(value)
                        break
    return ids


__all__ = ["EvaluationDataset", "load_dataset", "validate_dataset"]
