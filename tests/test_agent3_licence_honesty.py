"""No adapter may declare unconditional commercial_ok for copyleft or proprietary licences."""

from __future__ import annotations

from engine.multiengine import registry as reg

STRONG = frozenset({"GPL-2.0", "GPL-3.0", "AGPL-3.0", "Proprietary", "NVIDIA Source Code License"})
WEAK = frozenset({"MPL-2.0", "LGPL-2.1", "LGPL-3.0", "CeCILL-B"})


def test_commercial_ok_is_not_asserted_for_copyleft_or_proprietary_engines():
    for spec in reg.default_registry().all():
        if spec.licence in STRONG:
            assert spec.commercial_ok is False, f"{spec.engine_id} ({spec.licence})"
        elif spec.licence in WEAK:
            assert spec.commercial_ok is None, f"{spec.engine_id} ({spec.licence}): conditions apply"
