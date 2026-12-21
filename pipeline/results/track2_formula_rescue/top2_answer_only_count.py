"""Count the dev04 molecules whose Reach v2 evaluation top-2 formulas include a formula held ONLY by the answer.

The Reach v2 dev04 evaluation (`deep_reach_wide.run_dev04_wide_plan`, `virtual_np_stage.compute_wave_d_s4_known_for_dataset`)
takes the top-2 formulas from the cube's Condition-A `formula_rank`, with the answer in the index, and uses them in
Condition B too. When the answer is the only structure the index files under a formula, deleting it removes that formula
from the formula-to-isomer hand-off, so a faithful Condition B would not target it. This script counts those molecules
(folds 0-4), per dataset and per slice. Reads no CASMI file. Writes `top2_answer_only_count.json` beside itself.

  .venv/bin/python -I pipeline/results/track2_formula_rescue/top2_answer_only_count.py
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.formula_to_isomer.lookup import Index


def main() -> int:
    DC.assert_no_casmi(DC.DEV_DATASETS)
    _, molecules, base, _ = DC.load_cube(DC.resolve_cube_dir(), channels=[])
    truth = J._load_truth_keys(DC.DEV_DATASETS, base=base)
    idx = Index()
    key_col = idx.table.column("key")
    masks = J.build_slice_masks(molecules, tier="dev04")
    mids = molecules["molecule_id"].astype(str).to_numpy()
    flagged: set[str] = set()
    answer_formula_in_top2: set[str] = set()
    for ds in DC.DEV_DATASETS:
        b = base[base["dataset"].astype(str) == ds]
        for mid, g in b.groupby(b["molecule_id"].astype(str), sort=False):
            tk = set(truth.get(mid, set()))
            if not tk:
                continue
            seen: list[int] = []
            for fk in g.sort_values("formula_rank", kind="mergesort")["formula_key"].to_numpy(np.uint64):
                if int(fk) not in seen:
                    seen.append(int(fk))
                    if len(seen) >= 2:
                        break
            ans_fk = {int(x) for x in g.loc[g["is_answer"].to_numpy(bool), "formula_key"].to_numpy(np.uint64)}
            if ans_fk & set(seen):
                answer_formula_in_top2.add(mid)
            for fk in seen:
                a, bb = idx.span(fk)
                ks = set(key_col.slice(a, bb - a).to_pylist()) if bb > a else set()
                if ks and not (ks - tk):
                    flagged.add(mid)
    out = {"what": __doc__.split("\n")[0], "slices": {}}
    for sname in ("np_0_4", "enveda_0_4", "timsbench", "public_np_0_4", "gnps_0_4", "dev_0_4", "np_annotated", "dev_pubchem_only"):
        sel = set(mids[masks[sname]])
        out["slices"][sname] = {
            "n": len(sel),
            "top2_has_answer_only_formula": len(sel & flagged),
            "answer_formula_in_top2": len(sel & answer_formula_in_top2),
        }
    out["casmi_files_read"] = 0
    p = Path(__file__).resolve().parent / "top2_answer_only_count.json"
    p.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
