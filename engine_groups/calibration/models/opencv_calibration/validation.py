"""Validation rules for OpenCV calibration outputs."""


def validate_calibration_output(result) -> bool:
    if not result.ok():
        return False
    return any(item.payload is not None for item in result.results.items)
