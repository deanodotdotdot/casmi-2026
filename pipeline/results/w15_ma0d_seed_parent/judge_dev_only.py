"""Official judge entry point with dev-only Arrow guards installed in its process."""
from pathlib import Path
import atexit
import json
import runpy
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from pipeline.results.w15_ma0d_seed_parent import strict_io

strict_io.install_read_guards()
def write_guard_receipt():
    if "--out-json" in sys.argv:
        path = Path(sys.argv[sys.argv.index("--out-json") + 1])
        path.with_suffix(".guard.json").write_text(json.dumps({**strict_io.lock_receipt(),
            "reads": strict_io.read_log()}, indent=2) + "\n")
atexit.register(write_guard_receipt)
sys.argv[0] = str(ROOT / "pipeline/evaluation/judge.py")
runpy.run_path(sys.argv[0], run_name="__main__")
