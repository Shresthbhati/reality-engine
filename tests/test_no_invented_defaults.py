"""FX04 - invented numbers (docs/integrity/INTEGRITY_GAP_REGISTER.md).

One test per register row: a field that has no measured value must be None
(unknown), never a plausible-looking constant. Each assertion is the row's
own assertion, written before the default was changed.
"""

from __future__ import annotations

from world_ir.schema_v1 import Measurement


def test_measurement_precision_is_unknown_when_not_measured():
    """IG-A3: Measurement.precision defaulted to 0.01 -- a manufactured precision."""
    assert Measurement(value=1, unit="meter").precision is None
