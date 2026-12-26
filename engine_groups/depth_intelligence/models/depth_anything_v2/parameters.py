"""Parameter schema for Depth Anything V2."""

PARAMETER_SCHEMA = {
    "checkpoint": {"type": "str", "default": "depth-anything/Depth-Anything-V2-Small-hf"},
    "device": {"type": "str", "default": None},
    "input_size": {"type": "int", "default": None},
}

PARAMETER_DEFAULTS = {"checkpoint": "depth-anything/Depth-Anything-V2-Small-hf", "device": None}

PARAMETER_RANGES = {}
