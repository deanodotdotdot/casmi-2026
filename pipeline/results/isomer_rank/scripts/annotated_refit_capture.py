"""Drive combined.capture for a written set into build/annotated_refit/captures (run with -I from the checkout root)."""
import sys
from pathlib import Path
ROOT = Path.cwd()
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "pipeline/results/isomer_rank/scripts"))
import combined as C

if __name__ == "__main__":  # the stage's pools may start fresh interpreters that import this file
    C.STORES.append(Path("/home/dean/mass-spec-exp-combined/build/glacier/cache/MH_35eV"))
    name, procs = sys.argv[1], int(sys.argv[2])
    for ds in sys.argv[3:]:
        C.capture(ds, "S_" + name, procs, False, out_root=ROOT / "build/annotated_refit/captures")
