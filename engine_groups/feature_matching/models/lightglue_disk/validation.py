"""Validation rules for LightGlue DISK outputs."""


def validate_matching_output(result) -> bool:
    if not result.ok():
        return False
    return any(item.payload is not None for item in result.results.items)
