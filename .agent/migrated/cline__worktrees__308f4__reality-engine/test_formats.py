import sys
sys.path.insert(0, '.')
from sdk.reality import EXPORT_FORMATS
print('Supported export formats:', sorted(EXPORT_FORMATS))