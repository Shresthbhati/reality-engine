PARAMETER_SCHEMA = {
    "image_a": {"type": "str", "default": None},
    "image_b": {"type": "str", "default": None},
    "eid_a": {"type": "str", "default": "a"},
    "eid_b": {"type": "str", "default": "b"},
    "max_side": {"type": "int", "default": 960},
    "ransac_px": {"type": "float", "default": 1.0},
}
PARAMETER_DEFAULTS = {"max_side": 960, "ransac_px": 1.0, "eid_a": "a", "eid_b": "b"}
PARAMETER_RANGES = {}
