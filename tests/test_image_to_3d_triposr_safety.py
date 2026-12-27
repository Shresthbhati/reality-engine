"""CPU-only safety tests for TripoSR direct image loading."""

from __future__ import annotations

import contextlib
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from engine.multiengine import image_to_3d_triposr as tsr


def _make_rgba_image(size: tuple[int, int] = (32, 32)) -> Image.Image:
    img = Image.new("RGBA", size, (0, 0, 0, 0))
    img.paste((220, 40, 40, 255), (4, 4, size[0] - 4, size[1] - 4))
    return img


@pytest.mark.parametrize("fmt,ext", [("BMP", ".bmp"), ("GIF", ".gif")])
def test_load_image_refuses_unsupported_formats(tmp_path: Path, fmt: str, ext: str) -> None:
    path = tmp_path / f"photo{ext}"
    Image.new("RGB", (16, 16), (10, 20, 30)).save(path, format=fmt)
    with pytest.raises(ValueError, match="PNG, JPEG or WebP"):
        tsr._load_image(path)


def test_load_image_refuses_oversized_dimensions_before_decode(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = tmp_path / "huge.png"
    path.write_bytes(b"placeholder")
    closed = False
    loaded = False

    class FakeImage:
        width = 8000
        height = 5001  # 40_008_000 > 40_000_000

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            nonlocal closed
            closed = True

        def load(self):
            nonlocal loaded
            loaded = True

        def convert(self, mode):
            raise AssertionError("convert() must not be called for oversized images")

    def fake_open(p, *, formats=None):
        assert tuple(formats) == ("PNG", "JPEG", "WEBP")
        return FakeImage()

    monkeypatch.setattr(Image, "open", fake_open)
    with pytest.raises(ValueError, match="40 megapixels"):
        tsr._load_image(path)
    assert closed is True
    assert loaded is False


def test_load_image_converts_decompression_bomb_to_value_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = tmp_path / "bomb.png"
    path.write_bytes(b"placeholder")

    def fake_open(p, *, formats=None):
        raise Image.DecompressionBombError("too many pixels")

    monkeypatch.setattr(Image, "open", fake_open)
    with pytest.raises(ValueError, match="decompression safety limit"):
        tsr._load_image(path)


@pytest.mark.parametrize("payload", [b"", b"not an image", b"\x89PNG\r\n\x1a\ntruncated"])
def test_load_image_refuses_corrupt_or_truncated_bytes(tmp_path: Path, payload: bytes) -> None:
    path = tmp_path / "corrupt.png"
    path.write_bytes(payload)
    with pytest.raises(ValueError, match="PNG, JPEG or WebP"):
        tsr._load_image(path)


def test_load_image_accepts_valid_png_and_jpeg(tmp_path: Path) -> None:
    png_path = tmp_path / "object.png"
    _make_rgba_image((40, 30)).save(png_path, format="PNG")
    loaded_png = tsr._load_image(png_path)
    assert loaded_png.mode == "RGBA"
    assert loaded_png.size == (40, 30)

    jpg_path = tmp_path / "object.jpg"
    Image.new("RGB", (40, 30), (100, 150, 200)).save(jpg_path, format="JPEG")
    loaded_jpg = tsr._load_image(jpg_path)
    assert loaded_jpg.mode == "RGBA"
    assert loaded_jpg.size == (40, 30)


def test_generate_uses_safe_loader_with_mocked_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    img_path = tmp_path / "cutout.png"
    out_path = tmp_path / "out.obj"
    _make_rgba_image((40, 40)).save(img_path, format="PNG")

    class FakeMesh:
        def __init__(self):
            self.vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
            self.faces = np.array([[0, 1, 2]])
            self.is_watertight = False
            self.metadata = {}

        def export(self, path: Path):
            Path(path).write_text("mock obj", encoding="utf-8")

    class FakeModel:
        def __call__(self, images, device: str):
            assert len(images) == 1
            assert device == "cpu"
            return "codes"

        def extract_mesh(self, codes, has_vertex_color: bool, resolution: int):
            assert codes == "codes"
            return [FakeMesh()]

    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            is_available=lambda: False,
            reset_peak_memory_stats=lambda: None,
            empty_cache=lambda: None,
            max_memory_allocated=lambda: 0,
        ),
        no_grad=contextlib.nullcontext,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(tsr, "require_allowed", lambda name: None)
    monkeypatch.setattr(tsr, "missing", lambda: [])
    monkeypatch.setattr(tsr, "_load", lambda device: FakeModel())

    record = tsr.generate(img_path, out_path, resolution=64)
    assert out_path.is_file()
    sidecar = json.loads(out_path.with_name(out_path.name + ".json").read_text(encoding="utf-8"))
    assert record == sidecar
    assert record["provenance"] == "generated"
    assert record["device"] == "cpu"
