"""Drive combined.capture for the class-weight set into build/class_weights/captures (run with -I from the checkout root):
exp-combined's and exp-annotated-refit's GLACIER caches added to the stores (read only)."""
import sys
from pathlib import Path
ROOT = Path.cwd()
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "pipeline/results/isomer_rank/scripts"))
import combined as C

if __name__ == "__main__":  # the stage's pools may start fresh interpreters that import this file
    C.STORES.append(Path("/home/dean/mass-spec-exp-combined/build/glacier/cache/MH_35eV"))
    C.STORES.append(Path("/home/dean/mass-spec-exp-annotated-refit/build/glacier/cache/MH_35eV"))
    name, procs = sys.argv[1], int(sys.argv[2])
    for ds in sys.argv[3:]:
        C.capture(ds, "S_" + name, procs, False, out_root=ROOT / "build/class_weights/captures")
