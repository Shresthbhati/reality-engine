"""B18: the crop behind an attribute comes from the recorded photo and box, only when both exist, only for the owner."""
import asyncio
import importlib
import io

from PIL import Image

from world_ir.observation_table import ObservationTable


def test_observation_crop_endpoint(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from apps.api.auth import Role, issue_scoped_token

    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{(tmp_path / 'crop.db').as_posix()}")
    monkeypatch.setenv("STORAGE_ROOT", str(tmp_path / "artifacts"))
    monkeypatch.setenv("WORLDSTORE_ROOT", str(tmp_path / "ws"))
    monkeypatch.setenv("REALITY_SIGNING_KEY", "crop-secret")

    import apps.api.db as db_mod
    importlib.reload(db_mod)
    import apps.api.main as main_mod
    importlib.reload(main_mod)

    from apps.api.db import get_sessionmaker
    from apps.api.models import Evidence, World, WorldVersion
    from apps.api.storage import store_bytes

    photo = Image.new("RGB", (100, 80), (0, 0, 255))
    photo.paste((255, 0, 0), (10, 20, 40, 60))
    buf = io.BytesIO()
    photo.save(buf, "PNG")
    photo_uri = f"sha256://{store_bytes(buf.getvalue())[0]}"

    t = ObservationTable.empty(4)
    for i, (obs, img, box) in enumerate([("evd_a#0", "evd_a", (10, 20, 40, 60)), ("evd_a#1", "evd_a", (0, 0, 0, 0)),
                                         ("evd_gone#0", "evd_gone", (1, 1, 9, 9)), ("evd_other#0", "evd_other", (1, 1, 9, 9))]):
        t.obs_id[i], t.image_id[i], t.bbox_px[i] = obs, img, box
    t.save(tmp_path / "t.npz")
    table_uri = f"sha256://{store_bytes((tmp_path / 't.npz').read_bytes())[0]}"

    async def _setup():
        async with get_sessionmaker()() as db:
            db.add(World(id="wld_c", name="c", status="active", team_id="tenant-x", current_version_id="ver_2"))
            db.add(WorldVersion(id="ver_1", world_id="wld_c", report={"observations_artifact_uri": table_uri}))
            db.add(WorldVersion(id="ver_2", world_id="wld_c", parent_version_id="ver_1", report={}))  # a correction
            db.add(Evidence(id="evd_a", name="a.png", type="photo", team_id="tenant-x", artifact_uri=photo_uri))
            db.add(Evidence(id="evd_other", name="o.png", type="photo", team_id="tenant-y", artifact_uri=photo_uri))
            await db.commit()

    def auth(tenant):
        return {"Authorization": f"Bearer {issue_scoped_token(tenant, 'u', Role.EDITOR, secret='crop-secret')}"}

    with TestClient(main_mod.app) as c:
        asyncio.run(_setup())

        def get(obs, tenant="tenant-x", **params):
            return c.get("/api/worlds/wld_c/observation-crop", params={"obs_id": obs, **params}, headers=auth(tenant))

        for params in ({"version": "ver_1"}, {}):  # {} = current version, which inherits its parent's table
            r = get("evd_a#0", **params)
            assert r.status_code == 200, r.text
            assert r.headers["content-type"] == "image/png"
            crop = Image.open(io.BytesIO(r.content)).convert("RGB")
            assert crop.size == (30, 40)
            assert crop.getcolors() == [(1200, (255, 0, 0))]

        assert get("evd_a#1").status_code == 404          # no box recorded
        assert get("evd_gone#0").status_code == 404       # no photo recorded
        assert get("evd_other#0").status_code == 404      # another tenant's photo
        assert get("evd_a#9").status_code == 404          # unknown observation
        assert get("evd_a#0", "tenant-y").status_code == 404
        assert get("evd_a#0", version="nope").status_code == 404
        assert get("../../etc/passwd").status_code == 422
        assert c.get("/api/worlds/wld_c/observation-crop", params={"obs_id": "evd_a#0"}).status_code in (401, 404)  # anonymous sees nothing
