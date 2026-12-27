"""A new model is one file in ``engine/multiengine/adapters``: no registry or orchestrator edit."""

import sys

import pytest

from engine.multiengine import adapters
from engine.multiengine.contract import EngineRequest, Task
from engine.multiengine.executor import ExecutionManager, UnknownResources
from engine.multiengine.registry import RegistryError, default_registry, maximum_fidelity_registry

DROPIN = """
from engine.multiengine.adapters.base import BaseModelEngineAdapter
from engine.multiengine.contract import Availability, AvailabilityStatus, EngineSpec, Task
from engine.multiengine.observation import ObservationDraft

ENGINE_SPEC = EngineSpec(
    engine_id="{engine_id}", name="Drop-in", version="1", tasks=frozenset({{Task.DEPTH}}),
    input_schema="image", output_schema="depth",
    probe=lambda: Availability(AvailabilityStatus.AVAILABLE, "ok", evidence=("ok",)),
    licence="MIT", commercial_ok=True, integration="adapter",
)

class ENGINE_ADAPTER(BaseModelEngineAdapter):
    def _load_model_weights(self, device): pass

    def infer(self, request):
        return [ObservationDraft(task="depth", quantity="depth_median", source_id=request.sources[0],
                                 coordinate_system="camera", predicted={{"v": 1.0}},
                                 original_coordinates={{}}, confidence=None)]
"""


@pytest.fixture
def dropin(tmp_path, monkeypatch):
    """Put extra modules on the adapters package path without writing into the source tree."""
    monkeypatch.setattr(adapters, "__path__", [*adapters.__path__, str(tmp_path)])

    def add(module: str, source: str):
        (tmp_path / f"{module}.py").write_text(source, encoding="utf-8")

    before = set(sys.modules)
    yield add
    for name in set(sys.modules) - before:
        if name.startswith(adapters.__name__ + "."):
            del sys.modules[name]


def test_dropped_in_module_is_registered_and_runs(dropin):
    dropin("zz_dropin", DROPIN.format(engine_id="zz_dropin"))
    reg = maximum_fidelity_registry()
    built = adapters.create_adapters_for_registry(reg)
    assert "zz_dropin" in built
    report = ExecutionManager(reg, built, probe=UnknownResources()).run(
        Task.DEPTH, EngineRequest(sources=("img1",)), only={"zz_dropin"}
    )
    assert [r.status.value for r in report.runs] == ["succeeded"]
    assert report.runs[0].observations


PLAIN_DROPIN = """
from engine.multiengine.contract import (
    Availability, AvailabilityStatus, EngineAdapter, EngineError, EngineErrorKind, EngineRequest, EngineSpec, Task,
)
from engine.multiengine.observation import ObservationDraft

ENGINE_SPEC = EngineSpec(
    engine_id="{engine_id}", name="Plain drop-in", version="1", tasks=frozenset({{Task.DEPTH}}),
    input_schema="image", output_schema="depth",
    probe=lambda: Availability(AvailabilityStatus.AVAILABLE, "ok", evidence=("ok",)),
    licence="MIT", commercial_ok=True, integration="adapter",
)


class ENGINE_ADAPTER(EngineAdapter):
    spec = ENGINE_SPEC

    def validate_input(self, request: EngineRequest) -> None:
        if not request.sources:
            raise EngineError(EngineErrorKind.INVALID_INPUT, "no sources")

    def load(self, device) -> None:
        pass

    def unload(self) -> None:
        pass

    def infer(self, request):
        return [ObservationDraft(task="depth", quantity="depth_median", source_id=request.sources[0],
                                 coordinate_system="camera", predicted={{"v": 1.0}},
                                 original_coordinates={{}}, confidence=None)]
"""


def _run_only(reg, built, engine_id):
    return ExecutionManager(reg, built, probe=UnknownResources()).run(
        Task.DEPTH, EngineRequest(sources=("img1",)), only={engine_id}
    )


def test_dropped_in_module_is_in_the_default_registry_and_runs(dropin):
    dropin("zz_default_dropin", DROPIN.format(engine_id="zz_default_dropin"))
    reg = default_registry()
    assert reg.get("zz_default_dropin").engine_id == "zz_default_dropin"
    report = _run_only(reg, adapters.create_adapters_for_registry(reg), "zz_default_dropin")
    assert [r.status.value for r in report.runs] == ["succeeded"]
    assert report.runs[0].observations


def test_plain_engine_adapter_dropin_builds_and_runs(dropin):
    # a contract adapter that carries its spec as a class attribute and takes no constructor argument
    dropin("zz_plain_dropin", PLAIN_DROPIN.format(engine_id="zz_plain_dropin"))
    reg = maximum_fidelity_registry()
    built = adapters.create_adapters_for_registry(reg)
    assert built["zz_plain_dropin"].spec.engine_id == "zz_plain_dropin"
    report = _run_only(reg, built, "zz_plain_dropin")
    assert [r.status.value for r in report.runs] == ["succeeded"]
    assert report.runs[0].observations


ABSTRACT_DROPIN = """
from engine.multiengine.contract import Availability, AvailabilityStatus, EngineAdapter, EngineSpec, Task

ENGINE_SPEC = EngineSpec(
    engine_id="zz_abstract", name="Abstract drop-in", version="1", tasks=frozenset({Task.DEPTH}),
    input_schema="image", output_schema="depth",
    probe=lambda: Availability(AvailabilityStatus.AVAILABLE, "ok", evidence=("ok",)),
    licence="MIT", commercial_ok=True, integration="adapter",
)


class ENGINE_ADAPTER(EngineAdapter):
    spec = ENGINE_SPEC

    def validate_input(self, request) -> None:
        pass

    def load(self, device) -> None:
        pass

    def unload(self) -> None:
        pass
"""


def test_abstract_dropin_is_reported_and_does_not_break_the_others(dropin, caplog):
    dropin("zz_abstract", ABSTRACT_DROPIN)
    reg = maximum_fidelity_registry()
    assert reg.get("colmap")
    with pytest.raises(RegistryError):
        reg.get("zz_abstract")
    assert "zz_abstract" in caplog.text


def test_dropin_cannot_replace_a_registered_engine(dropin):
    dropin("zz_dup", DROPIN.format(engine_id="colmap"))
    with pytest.raises(RegistryError):
        maximum_fidelity_registry()


def test_broken_dropin_is_reported_and_does_not_break_the_others(dropin, caplog):
    dropin("zz_broken", "import a_package_that_does_not_exist\n")
    dropin("zz_half", "ENGINE_SPEC = object()\n")
    assert maximum_fidelity_registry().get("colmap")
    assert "zz_broken" in caplog.text and "zz_half" in caplog.text
