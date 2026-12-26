"""Registered-engine records and licence flags must not claim more than was read."""

from engine.hardware.weight_licenses import WEIGHT_MANIFEST
from engine.multiengine.candidates import CANDIDATES, INTEGRATE
from engine.multiengine.catalogue import get_catalogue
from engine.multiengine.recommend import EXTRAS, recommend


def _norm(name: str) -> str:
    return "".join(ch for ch in name.lower() if ch.isalnum())


def test_names_are_listed_once():
    names = [_norm(e.architecture_name) for e in get_catalogue().find()]
    names += [_norm(c.name) for c in CANDIDATES]
    names += [_norm(n) for v in EXTRAS.values() for n in v.split(", ")]
    assert not {n for n in names if names.count(n) > 1}


def test_claims_carry_evidence():
    for c in CANDIDATES:
        assert c.status == ("adapter" if c.name == "TripoSR" else "registered"), c.name
        if c.commercial is not None:
            assert c.source and c.checked_on, c.name
        if c.tier == INTEGRATE:
            assert c.commercial is True and c.code_licence and c.weight_licence, c.name


def test_catalogue_does_not_outclaim_the_weight_manifest():
    cat = get_catalogue()
    slots = {"depth_anything": "depth-01", "dinov2": "feat-05", "grounding_dino": "det-01", "florence2": "det-02",
             "owlvit": "det-03", "sam": "seg-01", "sam2": "seg-02", "sam3": "seg-03", "vggt_omega": "geom-05",
             "dust3r": "geom-06", "mast3r": "geom-07"}
    for engine_id, slot in slots.items():
        if not any(w.commercial_ok for w in WEIGHT_MANIFEST[engine_id]):
            assert cat.get(slot).commercial_use_ok is not True, slot


def test_registered_engines_are_never_recommended():
    r = recommend(vram_mb=24576)
    offered = {_norm(e["name"]) for items in r["engines"].values() for e in items}
    assert not offered & {_norm(c.name) for c in CANDIDATES}
    safe = recommend(vram_mb=24576, commercial_only=True)["registered_not_installed"]
    assert safe and all(c["commercial"] is True for c in safe)
