import time
import sys
sys.path.insert(0, '.')
start = time.time()
from world_ir.world_v1 import WorldIR
mid = time.time()
print("WorldIR import time:", mid - start)
print("WorldIR import OK")