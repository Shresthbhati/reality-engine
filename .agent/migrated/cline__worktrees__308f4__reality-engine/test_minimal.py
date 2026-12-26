import sys
sys.path.insert(0, '.')
# Minimal import test
print("Testing minimal imports...")
try:
    from world_ir.world_v1 import WorldIR
    print("  WorldIR import OK")
except Exception as e:
    print("  WorldIR import failed:", e)

try:
    from sdk.reality import EXPORT_FORMATS, export, UnsupportedExportFormatError
    print("  sdk.reality import OK")
    print("  EXPORT_FORMATS:", sorted(EXPORT_FORMATS))
except Exception as e:
    print("  sdk.reality import failed:", e)

try:
    from exporters.floorplan import export_to_floorplan_dxf_with_report, export_to_room_report_pdf_with_report
    print("  floorplan exporters import OK")
except Exception as e:
    print("  floorplan exporters import failed:", e)

try:
    from exporters.ifc_bridge import IFCBridgeError, export_world_to_ifc
    print("  ifc_bridge import OK")
except Exception as e:
    print("  ifc_bridge import failed:", e)

print("\nMinimal import test completed.")