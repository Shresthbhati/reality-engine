import time
import sys
sys.path.insert(0, '.')
start = time.time()
from sdk.reality import EXPORT_FORMATS, export, UnsupportedExportFormatError
mid = time.time()
print("sdk.reality import time:", mid - start)
print("EXPORT_FORMATS:", sorted(EXPORT_FORMATS))
print("export OK")