"""Export validation - concise version."""
import sys, time, hashlib, json
sys.path.insert(0, '.')
start = time.time()

from tests.integration.acceptance_helpers import world_with_rooms, world_metric_rooms
print(f"imports: {time.time()-start:.1f}s")

from sdk.reality import export, UnsupportedExportFormatError
print(f"sdk: {time.time()-start:.1f}s")

from exporters.floorplan import export_to_floorplan_dxf_with_report, export_to_room_report_pdf_with_report
print(f"floorplan: {time.time()-start:.1f}s")

from exporters.ifc_bridge import IFCBridgeError, export_world_to_ifc
print(f"ifc_bridge: {time.time()-start:.1f}s")

# glTF export
world = world_with_rooms()
content, report = export(world, "gltf")
if isinstance(content, (bytes, bytearray)):
    h1 = hashlib.sha256(content).hexdigest()[:16]
else:
    h1 = hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()[:16]
c2, r2 = export(world, "gltf")
if isinstance(c2, (bytes, bytearray)):
    h2 = hashlib.sha256(c2).hexdigest()[:16]
else:
    h2 = hashlib.sha256(json.dumps(c2, sort_keys=True).encode()).hexdigest()[:16]
print(f"glTF: hash1={h1} hash2={h2} match={h1==h2} exp={report.entities_exported} skip={report.entities_skipped}")

# DXF export
content, report = export_to_floorplan_dxf_with_report(world_metric_rooms())
text = content if isinstance(content, str) else content.decode("utf-8", errors="replace")
has_h = "HEADER" in text.upper()
has_e = "ENTITIES" in text.upper()
has_f = "EOF" in text.upper()
print(f"DXF: {len(text)}B H={has_h} E={has_e} F={has_f} exp={report.entities_exported} skip={report.entities_skipped}")

# PDF export
content, report = export_to_room_report_pdf_with_report(world_metric_rooms())
pdf_len = len(content) if isinstance(content, bytes) else "N/A"
print(f"PDF: {pdf_len}B exp={report.entities_exported} skip={report.entities_skipped}")

# IFC export
try:
    r = export_world_to_ifc(world, "/tmp/test.ifc")
    if isinstance(r, dict):
        written = r.get("written", [])
        skipped = r.get("skipped", {})
        print(f"IFC: written={len(written)} skipped={len(skipped)}")
    else:
        print(f"IFC: dict result {str(r)[:80]}")
except IFCBridgeError:
    print("IFC: IFCBridgeError (ifcopenshell absent or no exportable entities)")
except ImportError:
    print("IFC: ImportError (ifcopenshell not installed)")

print(f"\ntotal: {time.time()-start:.1f}s")