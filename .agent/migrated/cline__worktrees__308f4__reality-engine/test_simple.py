import time
start = time.time()
print(f"start: {start}")
import sys
print(f"after sys: {time.time()-start}")
sys.path.insert(0, '.')
print(f"after path: {time.time()-start}")
from sdk.reality import EXPORT_FORMATS
print(f"after sdk: {time.time()-start}")
elapsed = time.time() - start
print(f"total: {elapsed:.2f}s")
print(f"formats: {sorted(EXPORT_FORMATS)}")