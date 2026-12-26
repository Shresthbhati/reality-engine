"""Declared capabilities for MiDaS DPT-Hybrid."""

from engine_contracts.capability_contract import Capability, CapabilityDeclaration


def declare_capabilities() -> CapabilityDeclaration:
    return CapabilityDeclaration(
        capabilities=[
            Capability(
                task="monocular_depth_estimation",
                output_types=["depth_map"],
                input_formats=["image"],
                supported_backends=["cpu"],
            )
        ],
        known_limitations=["Relative inverse depth baseline; scale must be resolved downstream."],
        failure_modes=["Missing torch/torchvision dependencies", "PyTorch Hub download failure"],
    )
