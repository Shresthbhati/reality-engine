import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
from engine.core import gpu_lock
gpu_lock.LOCK = Path("C:/rr_timings/inner.lock")     # the outer shell holds the machine lock
import runpy
runpy.run_module("tests.integration.stage_server", run_name="__main__")
