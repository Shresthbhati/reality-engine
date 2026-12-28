"""QA01: re-run only off:maskrcnn with scripts/engine_ablation.run_child. The outer shell holds the machine GPU lock,
so this process and its child take the product's inner lock at a private path."""
import json, sys
from pathlib import Path
REPO = Path("C:/Users/shres/OneDrive/Desktop/codes/re-w-timings")
sys.path[:0] = [str(REPO), str(REPO / "scripts")]
from engine.core import gpu_lock
gpu_lock.LOCK = Path("C:/rr_timings/inner.lock")
import engine_ablation as ea
if sys.argv[1:2] == ["--child"]:
    raise SystemExit(ea.main())
ea.__file__ = __file__          # run_child starts this wrapper, so the child is patched too
ea.RUN_TIMEOUT_S = 5400
rec = ea.run_child(Path("C:/Users/shres/OneDrive/Desktop/codes/reality-engine/datasets/south_building"), "maskrcnn",
                   Path("C:/rr_timings/qa01"))
print(json.dumps(rec, indent=2))
Path("C:/rr_timings/qa01_record.json").write_text(json.dumps(rec, indent=2))
