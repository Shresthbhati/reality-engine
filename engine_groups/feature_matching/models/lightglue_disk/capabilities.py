"""Declared capabilities for LightGlue DISK."""

from engine_contracts.capability_contract import Capability, CapabilityDeclaration


def declare_capabilities() -> CapabilityDeclaration:
    return CapabilityDeclaration(
        capabilities=[
            Capability(
                task="feature_matching",
                output_types=["keypoints", "descriptors", "correspondences"],
                input_formats=["image_pair"],
                supported_backends=["cpu", "cuda"],
            )
        ],
        known_limitations=["Requires downloadable DISK/LightGlue checkpoints."],
        failure_modes=["Missing torch/kornia/lightglue dependencies", "Checkpoint download failure"],
    )
