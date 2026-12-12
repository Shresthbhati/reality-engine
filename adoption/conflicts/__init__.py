"""Phase 5: conflict detection, three-way merge, and resolution for adoption commits.

Flow: ``match_entities`` (Phase 4) -> ``detect_conflicts`` -> ``build_merge_plan`` (+ resolutions, optional policy)
-> ``apply_plan``. The plan is explicit data; nothing is applied while a conflict is unresolved.

Rule for applying spatial matches (answers "how do spatially matched candidates apply at commit"): a matched
pair's merge op is keyed by the HEAD (base) entity id. ``replace(target_id=<base id>, source_id=<candidate id>)``
copies only the chosen fields onto the existing HEAD entity, so the HEAD id survives, no duplicate is created, and
the candidate's own id never appears in the result. Only candidates Phase 4 could not pair become ``add`` ops
(target id = candidate id).

Rule 18 is an invariant of the engine: the engine never changes a user-edited HEAD entity unless an explicit
resolution accepts the reconstruction (``accept_reconstruction``, or ``merge_fields`` choosing ``theirs``). Nothing
is ever deleted without an explicit ``drop`` resolution.
"""
