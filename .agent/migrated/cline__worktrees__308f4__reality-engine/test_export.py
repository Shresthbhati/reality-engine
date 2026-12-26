import sys
sys.path.insert(0, '.')
from tests.integration.acceptance_helpers import world_with_rooms, world_metric_rooms
from sdk.reality import export, UnsupportedExportFormatError
from exporters.floorplan import export_to_floorplan_dxf_with_report, export_to_room_report_pdf_with_report
from exporters.ifc_bridge import IFCBridgeError, export_world_to_ifc
from world_ir.schema_v1 import Entity, EntityType, Geometry, GeometryType, Vector3, Relationship, RelationshipKind
from world_ir.world_v1 import WorldIR
from provenance import Provenance
import json
import os

# Build a simple world with rooms
world = world_with_rooms()
print("World created with", len(world.entities), "entities")

# Test glTF export
print("\n--- Testing glTF export ---")
try:
    content, report = export(world, "gltf")
    print("glTF content type:", type(content))
    if isinstance(content, (bytes, bytearray)):
        print("glTF content length:", len(content))
    if isinstance(content, dict):
        print("glTF content keys:", list(content.keys())[:5])
    print("glTF report:", report)
    print("  entities_exported:", report.entities_exported)
    print("  entities_skipped:", report.entities_skipped)
    print("  skip_reasons:", report.skip_reasons)
except UnsupportedExportFormatError as e:
    print("UnsupportedFormatError:", e)
except Exception as e:
    print("Error:", type(e).__name__, ":", e)

# Test DXF export
print("\n--- Testing DXF export ---")
try:
    content, report = export_to_floorplan_dxf_with_report(world)
    print("DXF content type:", type(content))
    if isinstance(content, str):
        print("DXF content length (chars):", len(content))
        print("DXF starts with:", content[:50])
    print("DXF report:", report)
    print("  entities_exported:", report.entities_exported)
except Exception as e:
    print("Error:", type(e).__name__, ":", e)

# Test PDF export
print("\n--- Testing PDF export ---")
try:
    content, report = export_to_room_report_pdf_with_report(world)
    print("PDF content type:", type(content))
    if isinstance(content, bytes):
        print("PDF content length (bytes):", len(content))
        print("PDF starts with:", content[:20])
    print("PDF report:", report)
    print("  entities_exported:", report.entities_exported)
except Exception as e:
    print("Error:", type(e).__name__, ":", e)

# Test IFC export
print("\n--- Testing IFC export ---")
try:
    content, report = export_world_to_ifc(world, "/tmp/test.ifc")
    print("IFC content type:", type(content))
    if isinstance(content, bytes):
        print("IFC content length (bytes):", len(content))
    print("IFC report:", report)
    print("  entities_exported:", report.get("written", []) if report else "N/A")
    print("  entities_skipped:", report.get("skipped", {}) if report else "N/A")
except IFCBridgeError as e:
    print("IFCBridgeError:", e)
except ImportError as e:
    print("ImportError (IfcOpenShell not installed):", e)
except Exception as e:
    print("Error:", type(e).__name__, ":", e)

print("\n--- All export tests completed ---")