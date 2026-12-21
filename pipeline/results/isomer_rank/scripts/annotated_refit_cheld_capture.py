"""The guard's capture of "C with c held at 17.767" (the manager's addition, 18 November 2026): the step-C set's block with
the c-held fit of `annotated_refit.py parts2` (every development fold), installed in memory only (no set is written), run
through the stage on the first guard sample of GNPS timsTOF stress (combined.capture), into
build/annotated_refit/captures/S_<the C set>-cheld/. Run from the checkout's root with -I."""
import json
import sys
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "pipeline/results/isomer_rank/scripts"))
import combined as C  # noqa: E402

if __name__ == "__main__":
    from pipeline.isomer_rank import weights as W
    src = "ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable-refit-c"
    fit = json.loads((ROOT / "build/annotated_refit/dev_vendor.json").read_text())["parts_of_C_2"]["fits"]["C, c held"]["all_folds"]
    block = {k: v for k, v in W.COMBINER[src].items() if k != "provenance"}
    block.update({k: fit[k] for k in ("f", "l", "an", "npflag", "npobt", "lambda", "b")})
    block["c"] = W.COMBINER["ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable"]["c"]
    block["provenance"] = {"in memory": "annotated_refit_cheld_capture.py: step C with c held at the vendor set's, not written"}
    name = src + "-cheld"
    W.COMBINER[name] = block
    print(json.dumps({k: block[k] for k in ("f", "l", "an", "npflag", "npobt", "lambda", "b", "c")}), flush=True)
    C.STORES.append(Path("/home/dean/mass-spec-exp-combined/build/glacier/cache/MH_35eV"))
    C.capture("gnps_timstof_stress", "S_" + name, int(sys.argv[1]), False, out_root=ROOT / "build/annotated_refit/captures")
