"""Evaluation dataset manager: loading and validation."""

from __future__ import annotations

from engine.multiengine.evaluation_dataset import EvaluationDataset, load_dataset, validate_dataset


def test_valid_dataset_loads_successfully(tmp_path):
    (tmp_path / "a.jpg").write_bytes(b"\xff\xd8\xff fake jpeg")
    (tmp_path / "b.png").write_bytes(b"\x89PNG fake png")
    (tmp_path / "ground_truth.json").write_text(
        '{"dataset_id": "room-1", "images": [{"image_id": "a.jpg"}, {"image_id": "b.png"}]}',
        encoding="utf-8",
    )

    dataset = load_dataset(tmp_path)
    assert isinstance(dataset, EvaluationDataset)
    assert dataset.dataset_id == "room-1"
    assert len(dataset.images) == 2
    assert all(img.endswith((".jpg", ".png")) for img in dataset.images)
    assert dataset.ground_truth is not None

    validated = validate_dataset(dataset)
    assert validated is dataset


def test_missing_image_raises_validation_error(tmp_path):
    (tmp_path / "a.jpg").write_bytes(b"\xff\xd8\xff")
    dataset = load_dataset(tmp_path)
    # Remove one image after loading so validation fails.
    (tmp_path / "a.jpg").unlink()

    try:
        validate_dataset(dataset)
    except ValueError as exc:
        assert "missing" in str(exc).lower() or "missing on disk" in str(exc)
    else:
        raise AssertionError("expected ValueError for missing image")


def test_ground_truth_referencing_unknown_image_raises(tmp_path):
    (tmp_path / "a.jpg").write_bytes(b"\xff\xd8\xff")
    (tmp_path / "ground_truth.json").write_text(
        '{"images": [{"image_id": "missing.jpg"}]}', encoding="utf-8",
    )
    dataset = load_dataset(tmp_path)

    try:
        validate_dataset(dataset)
    except ValueError as exc:
        assert "unknown" in str(exc).lower() or "references unknown" in str(exc)
    else:
        raise AssertionError("expected ValueError for unknown ground-truth image")


def test_dataset_without_images_raises(tmp_path):
    (tmp_path / "notes.txt").write_text("not an image")

    try:
        load_dataset(tmp_path)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for dataset with no images")


def test_none_dataset_raises():
    try:
        validate_dataset(None)  # type: ignore[arg-type]
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for None dataset")


def test_validate_returns_same_dataset_instance(tmp_path):
    (tmp_path / "x.jpg").write_bytes(b"\xff\xd8\xff")
    dataset = load_dataset(tmp_path)
    assert validate_dataset(dataset) is dataset

