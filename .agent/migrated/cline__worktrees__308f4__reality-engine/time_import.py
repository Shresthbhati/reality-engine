import time
import sys
sys.path.insert(0, '.')
start = time.time()
from sdk.reality import EXPORT_FORMATS
elapsed = time.time() - start
print(f'import time: {elapsed:.2f}s')
print(f'EXPORT_FORMATS: {sorted(EXPORT_FORMATS)}')