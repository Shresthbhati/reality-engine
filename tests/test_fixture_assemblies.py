"""Switchboards, sockets, switches and ceiling fans survive from observation to the GLB as separate parts."""
import numpy as np
import pytest

from engine.pipeline.single_image_fixtures import place_wall_fixtures
from exporters.gltf.exporter import export_to_gltf
from exporters.ifc_bridge import _resolve_ifc_class
from perception.detail.crop_pass import HighResCropPass
from perception.detection.interface import ImageDetection
from perception.detection.open_vocab import OpenVocabDetector
from perception.detection.policy import STRUCTURE_QUERIES, canonical
from perception.entities.ceiling_fan import BladeObservation, CylinderPart, RodPart, build_ceiling_fan
from perception.entities.switchboard import ModuleObservation, PlateObservation, build_switchboard
from perception.ontology import get_default_ontology
from provenance import Provenance
from world_ir import WorldIR

SOCKET = "electrical.switchboard.module.socket"
SWITCH = "electrical.switchboard.module.switch"
F, CX, CY, Z = 600.0, 400.0, 300.0, 3.0


class _Wall:
    def __init__(self):
        self.plane = type("P", (), {"plane_id": "wall_n"})()
        self.normal, self.d = (0.0, 0.0, -1.0), Z


class _Backend:
    model_label = "mock@1"

    def __init__(self, dets):
        self.dets = dets

    def detect(self, image, prompts):
        return self.dets


def _place(dets):
    world = WorldIR(id="w")
    crop = HighResCropPass(detector=OpenVocabDetector(backend=_Backend(dets)), crop_padding_ratio=0.0)
    pix = [(r, c) for r in (0, 599) for c in (0, 799)]
    facts = place_wall_fixtures(world, type("I", (), {"id": "img1"})(), {"wall_n": pix}, [_Wall()], f=F, cx=CX, cy=CY,
                                w=800, h=600, crop_pass=crop, image_array=np.zeros((600, 800, 3), np.uint8))
    return world, facts


def _det(label, box):
    return ImageDetection(label=label, score=0.9, box_xyxy=box)


def test_crop_pass_asks_for_the_switchboard_plate_too():
    assert "electrical.switchboard" in HighResCropPass.DEFAULT_TARGET_CLASSES


def test_detected_plate_and_modules_reach_the_glb_as_separate_measured_nodes():
    world, _ = _place([_det("switchboard", (300, 250, 360, 290)), _det("electrical socket", (335, 260, 355, 280)),
                       _det("light switch", (305, 260, 320, 280))])
    by_class = {e.custom_properties["entity_class"]: e for e in world.entities.values()}
    assert set(by_class) == {"electrical.switchboard", SOCKET, SWITCH}
    plate = by_class["electrical.switchboard"]
    # 60 x 40 px at 3 m with f=600 -> 0.30 x 0.20 model units, measured from the box, not a typical size
    assert plate.custom_properties["dimensions"]["width"]["value"] == pytest.approx(0.30)
    assert plate.custom_properties["dimensions"]["height"]["value"] == pytest.approx(0.20)
    assert plate.custom_properties["dimensions"]["protrusion"]["state"] == "UNKNOWN"
    assert by_class[SOCKET].transform["position"]["x"] == pytest.approx((345 - CX) / F * Z)
    assert any(r.target_id == "wall_n" for r in plate.relationships)
    assert sorted(plate.component_ids) == sorted([by_class[SOCKET].id, by_class[SWITCH].id])
    assert len(export_to_gltf(world)["nodes"]) == 3


def test_a_module_without_an_observed_plate_gets_no_invented_plate_and_no_standard_size():
    world, _ = _place([_det("electrical socket", (300, 250, 330, 280))])
    (ent,) = world.entities.values()
    assert ent.custom_properties["entity_class"] == SOCKET
    geom = world.geometries[ent.geometry_ids[0]]
    assert geom.bounds_max.x - geom.bounds_min.x == pytest.approx(30 / F * Z)


def test_nothing_observed_creates_nothing():
    assert _place([])[0].entities == {}
    assert build_ceiling_fan("fan", axis_point=(0, 3, 0)).entities == []


def test_user_placed_switchboard_is_labelled_user_specified():
    b = build_switchboard(PlateObservation((0, 1, 0), (0, 0, 1), size_m=(0.15, 0.09)), [ModuleObservation(SWITCH, (0, 1, 0))],
                          entity_id="sb", metric=True, source="user")
    for e in b.entities:
        assert e.provenance == Provenance.GENERATED and e.custom_properties["source"] == "user-specified"
        assert not e.observations
    assert b.plate.custom_properties["dimensions"]["width"]["state"] == "USER_SPECIFIED"


def _fan(**kw):
    return build_ceiling_fan(
        "fan1", axis_point=(1.0, 3.0, 2.0), metric=True,
        rod=RodPart(length_m=0.3, radius_m=0.012, evidence_ids=("i",)),
        motor=CylinderPart(radius_m=0.12, height_m=0.1, evidence_ids=("i",)),
        hub=CylinderPart(radius_m=0.08, height_m=None, evidence_ids=("i",)),
        blades=[BladeObservation(a, 0.5, 0.12, evidence_ids=("i",)) for a in (0.0, 2.1, 4.2)], **kw)


def test_ceiling_fan_is_motor_hub_rod_and_only_the_observed_blades_with_a_rotation_axis():
    b = _fan()
    parts = [e.custom_properties["part"] for e in b.entities[1:]]
    assert parts == ["rod", "motor", "hub", "blade", "blade", "blade"]
    fan = b.entities[0]
    assert fan.custom_properties["rotation_axis"] == {"origin": [1.0, 3.0, 2.0], "direction": [0.0, -1.0, 0.0]}
    assert fan.custom_properties["blade_count"] == 3 and fan.custom_properties["blade_count_state"] == "lower_bound"
    hub = b.entities[3]
    assert hub.geometry_ids == [] and hub.custom_properties["dimensions"]["height"]["state"] == "UNKNOWN"
    world = b.add_to(WorldIR(id="w"))
    nodes = export_to_gltf(world)["nodes"]
    nodes = [n for n in nodes if "mesh" in n]     # the sized root has an empty node
    assert len(nodes) == 5  # rod, motor, 3 blades (hub height unknown -> no shape invented)
    assert all(n["extras"]["rotation_axis"]["direction"] == [0.0, -1.0, 0.0] for n in nodes)
    blades = [n for n in nodes if n["extras"]["part"] == "blade"]
    assert all(n["scale"][0] == pytest.approx(0.5) and "rotation" in n for n in blades)
    assert _resolve_ifc_class(fan) == "IfcFan"
    # each node's scale + rotation + translation reproduces the recorded world box
    from scipy.spatial.transform import Rotation
    corners = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)])
    for e in (e for e in b.entities if e.geometry_ids):
        t, g = e.transform, world.geometries[e.geometry_ids[0]]
        pts = Rotation.from_quat([t["rotation"][k] for k in "xyzw"]).apply(corners * [t["scale"][k] for k in "xyz"])
        pts += [t["position"][k] for k in "xyz"]
        assert pts.min(0) == pytest.approx([g.bounds_min.x, g.bounds_min.y, g.bounds_min.z])


def test_unevidenced_fan_part_is_rejected_unless_the_user_placed_it():
    motor = CylinderPart(radius_m=0.1, height_m=0.1)
    assert build_ceiling_fan("f", axis_point=(0, 3, 0), motor=motor).entities == []
    b = build_ceiling_fan("f", axis_point=(0, 3, 0), motor=motor, source="user")
    assert all(e.custom_properties["source"] == "user-specified" for e in b.entities)


def test_ifc_classes_of_modules():
    b = build_switchboard(PlateObservation((0, 1, 0), (0, 0, 1)), [ModuleObservation(SOCKET, (0, 1, 0)),
                          ModuleObservation(SWITCH, (0.1, 1, 0))], entity_id="sb")
    assert sorted(_resolve_ifc_class(e) for e in b.entities) == ["IfcElectricDistributionBoard", "IfcOutlet",
                                                                 "IfcSwitchingDevice"]


def test_wardrobe_pc_cabinet_and_drawer_unit_are_three_classes():
    onto = get_default_ontology()
    paths = [onto.resolve_or_unknown(q).path for q in ("wardrobe", "pc cabinet", "drawer unit")]
    # "wardrobe" already resolves to the almirah node (it lists wardrobe as a synonym); what matters is three classes
    assert len(set(paths)) == 3 and paths[0] in ("furniture/storage/almirah", "furniture/storage/wardrobe")
    assert paths[1:] == ["furniture/storage/pc_cabinet", "furniture/storage/drawer_unit"]
    assert onto.resolve_or_unknown("computer tower").path == "furniture/storage/pc_cabinet"
    assert onto.resolve_or_unknown("chest of drawers").path == "furniture/storage/drawer_unit"
    from perception.detection.grounded_scene import SCENE_PROMPTS
    for q in ("wardrobe", "pc cabinet", "drawer unit"):
        assert q in SCENE_PROMPTS and q in STRUCTURE_QUERIES
        assert canonical(q) == q
