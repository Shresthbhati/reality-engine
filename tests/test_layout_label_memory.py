"""Surface labels must not be post-processed at photo size: 150 class channels at 12 MP is several GB of VRAM."""
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")


def test_labels_are_computed_small_and_returned_at_photo_size():
    import torch
    from PIL import Image

    from perception.layout.learned_models import SEG_LABEL_SIDE, LayoutModels

    class Batch(dict):
        def to(self, _device):
            return self

    class Depth:
        def __call__(self, images, return_tensors):
            return Batch()

        def post_process_depth_estimation(self, _out, target_sizes):
            return [{"predicted_depth": torch.ones(target_sizes[0])}]

    seen = []

    class Seg:
        def __call__(self, images, return_tensors):
            return Batch()

        def post_process_semantic_segmentation(self, _out, target_sizes):
            seen.append(target_sizes[0])
            return [torch.zeros(target_sizes[0], dtype=torch.long)]

    models = LayoutModels(device="cpu")
    model = lambda **_: None
    model.config = SimpleNamespace(id2label={0: "wall"})
    models._depth, models._depth_proc, models._seg, models._seg_proc = model, Depth(), model, Seg()
    result = models.analyze(Image.new("RGB", (4000, 3000)))

    assert max(seen[0]) == SEG_LABEL_SIDE
    assert result.label_map.shape == (3000, 4000) and result.masks["wall"].all()
