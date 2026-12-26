"""Declared capabilities for Depth Anything V2."""

from engine_contracts.capability_contract import Capability, CapabilityDeclaration


def declare_capabilities() -> CapabilityDeclaration:
    return CapabilityDeclaration(
        capabilities=[
            Capability(
                task="monocular_depth_estimation",
                output_types=["depth_map"],
                input_formats=["image"],
                supported_backends=["cpu", "cuda"],
            )
        ],
        known_limitations=["Relative inverse depth only; scale must be resolved downstream."],
        failure_modes=["Missing torch/transformers dependencies", "Checkpoint download failure"],
    )
