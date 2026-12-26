"""Typed ports for feature matching."""

from port_system.port_registry import Port, PortRegistry


def build_ports() -> PortRegistry:
    registry = PortRegistry()
    registry.register(
        Port(
            port_id="feature_matching_port_001",
            port_type="model",
            input_contract="image_pair",
            output_contract="correspondences",
        )
    )
    return registry
