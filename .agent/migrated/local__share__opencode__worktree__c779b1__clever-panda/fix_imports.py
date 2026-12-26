with open('world_ir/observations.py', 'rb') as f:
    data = f.read()
old = b'from __future__ import annotations\r\n\r\nfrom dataclasses import dataclass\r\nfrom enum import Enum\r\nfrom typing import Optional, Tuple\r'
new = b'from __future__ import annotations\r\n\r\nfrom dataclasses import dataclass, field\r\nfrom typing import Any, Dict, List, Optional, Tuple\r\n\r\nfrom provenance import Provenance, Uncertainty\r'
if old in data:
    print('Found old string!')
    data = data.replace(old, new, 1)
    with open('world_ir/observations.py', 'wb') as f:
        f.write(data)
    print('Replaced successfully')
else:
    print('Old string not found')
    lines = data.split(b'\n')
    for i in range(17, 23):
        print(f'{i+1}: {lines[i]!r}')