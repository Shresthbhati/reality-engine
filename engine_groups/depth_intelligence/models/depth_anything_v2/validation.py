"""Validation rules for Depth Anything V2 outputs."""


def validate_depth_output(result) -> bool:
    if not result.ok():
        return False
    return any(item.payload is not None for item in result.results.items)
