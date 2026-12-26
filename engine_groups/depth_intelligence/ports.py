"""Typed port definitions for depth_intelligence."""


from port_system.port_registry import Port, PortRegistry


def build_ports() -> PortRegistry:
    registry = PortRegistry()
    registry.register(
        Port(
            port_id="depth_port_001",
            port_type="model",
            input_contract="image",
            output_contract="depth_map",
        )
    )
    return registry
