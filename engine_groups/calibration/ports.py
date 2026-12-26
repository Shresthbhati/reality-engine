"""Typed ports for calibration."""

from port_system.port_registry import Port, PortRegistry


def build_ports() -> PortRegistry:
    registry = PortRegistry()
    registry.register(
        Port(
            port_id="calibration_port_001",
            port_type="model",
            input_contract="image_pair",
            output_contract="camera_intrinsics",
        )
    )
    registry.register(
        Port(
            port_id="calibration_port_002",
            port_type="model",
            input_contract="point_correspondence",
            output_contract="camera_extrinsics",
        )
    )
    return registry
