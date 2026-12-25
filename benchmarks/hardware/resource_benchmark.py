"""Compatibility alias for ``pc_resource_benchmark``."""

from benchmarks.hardware.pc_resource_benchmark import *  # noqa: F401,F403
from benchmarks.hardware.pc_resource_benchmark import (  # noqa: F401
    BenchmarkResult,
    StageResult,
    machine_metadata,
    run_pc_resource_benchmark,
)

run_resource_benchmark = run_pc_resource_benchmark
ResourceBenchmarkResult = BenchmarkResult
