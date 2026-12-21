"""The vendor set's library-off runs on the development datasets (the inputs of exp-combined's tree, read only), into
this checkout's build/batch_assignment/runs/<dataset>/: the base of the batch-assignment experiment's second pass
(batch_assignment.py). Usage: batch_assignment_runs.py DATASET ... (timsbench_plant_standards enveda_natural_products
public_natural_products; about 35 s, 66 s and 14 min on 6 processes)."""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from pipeline.isomer_rank import stage as isomer_rank  # noqa: E402

SET = "ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable"
TREE = Path("/home/dean/mass-spec-exp-combined/build/evaluation_runs/branches/exp-combined")
MAIN = Path("/home/dean/mass-spec/build/evaluation_runs")
F = Path("/home/dean/mass-spec-exp-ranker-ensemble/build/ranker_ensemble/cosines_full")
STORES = Path("/home/dean/mass-spec-exp-combined/build/combined/stores.txt").read_text().split() + [
    "/home/dean/mass-spec-exp-combined/build/glacier/cache/MH_35eV"]
OUT = ROOT / "build/batch_assignment/runs"


def main() -> None:
    for ds in sys.argv[1:]:
        run_one(ds)


def run_one(ds: str) -> None:
    t = time.time()
    d = TREE / ds / "up_to_3_spectra"
    cos = [Path("/home/dean/mass-spec/build/evaluation_cosines/sim67") / ds, F / "sim50" / ds, F / "final30" / ds]
    isomer_rank.run(d / "formula_to_isomer", MAIN / ds / "up_to_3_spectra" / "spectra", OUT / ds, reference=None, hide=None, weights=SET,
                    cosines=cos, threads=6, processes=6, analogue_reference=isomer_rank.REFERENCE_DIR, analogue_hide=d / "hide_noref.parquet",
                    simulations=STORES, simulation_cache=ROOT / "build/glacier/cache/MH_35eV",
                    obtainable=ROOT / "build/isomer_rank/coconut_obtainable.parquet")
    print(f"{ds}: {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":  # the stage's spawned workers import this file again
    main()
