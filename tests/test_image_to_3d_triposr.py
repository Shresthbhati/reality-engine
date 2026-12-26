"""TripoSR adapter: input guard, ViT key renaming and the marching-cubes stand-in (no weights needed)."""

import numpy as np
import pytest
from PIL import Image

from engine.multiengine import image_to_3d_triposr as tsr


def test_prepare_centres_a_cut_out_on_grey():
    img = Image.new("RGBA", (100, 100), (0, 0, 0, 0))
    img.paste((255, 0, 0, 255), (10, 10, 30, 50))
    out = np.array(tsr.prepare(img))
    side = out.shape[0]
    assert out.shape == (side, side, 3) and side == int(40 / 0.85)
    assert tuple(out[0, 0]) == (128, 128, 128) and tuple(out[side // 2, side // 2]) == (255, 0, 0)


@pytest.mark.parametrize("colour", [(9, 9, 9, 255), (9, 9, 9, 0)])
def test_prepare_refuses_an_image_without_a_cut_out(colour):
    with pytest.raises(ValueError):
        tsr.prepare(Image.new("RGBA", (8, 8), colour))


def test_checkpoint_vit_names_are_renamed():
    old = "image_tokenizer.model.encoder.layer.0.attention.attention.query.weight"
    new = "image_tokenizer.model.layers.0.attention.q_proj.weight"
    other = "backbone.output.dense.weight"
    assert tsr._match_vit_names({old: 1, other: 2}, {new: 0, other: 0}) == {new: 1, other: 2}


def test_marching_cubes_faces_point_outward():
    torch = pytest.importorskip("torch")
    pytest.importorskip("mcubes")
    trimesh = pytest.importorskip("trimesh")
    g = torch.linspace(-1, 1, 32)
    x, y, z = torch.meshgrid(g, g, g, indexing="ij")
    # upstream hands marching cubes a level that is positive inside, then reverses the axes again
    v, f = tsr._marching_cubes(0.5 - ((x - 0.3) ** 2 + y**2 + z**2).sqrt(), 0.0)
    mesh = trimesh.Trimesh(v.numpy()[:, [2, 1, 0]], f.numpy())
    assert mesh.volume > 0
    assert mesh.center_mass[0] > mesh.center_mass[2]  # the off-centre axis stays on x


def test_stand_ins_survive_a_second_import(monkeypatch, tmp_path):
    (tmp_path / "tsr").mkdir()
    (tmp_path / "tsr" / "__init__.py").write_text("")
    (tmp_path / "tsr" / "system.py").write_text("TSR = 1")
    monkeypatch.setenv("REALITY_TRIPOSR_DIR", str(tmp_path))
    monkeypatch.setattr("sys.path", list(__import__("sys").path))
    for name in ("tsr", "tsr.system", "rembg", "imageio", "torchmcubes"):
        monkeypatch.delitem(__import__("sys").modules, name, raising=False)
    assert tsr._import_tsr() == tsr._import_tsr() == 1
