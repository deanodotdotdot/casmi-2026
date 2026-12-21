"""MA-0A sub-experiment A3: CPU wall-clock of W13-C1 v2 + T07 scoring against the number of views V (0 CU).

Takes the dev04 (folds 0..4) molecules of Enveda natural products, TIMS Bench plant standards and Public natural
products that have more than 9 query spectra, and scores each with the first 3, 6, 9 views and with all views, in one
process with one torch thread (`score_per_view._score_shard`, the same code as the per-view scoring run). Each timing
includes the candidate graph encoding, which does not depend on V; the order of the V settings is repeated twice
(3, 6, 9, all, all, 9, 6, 3) and the median is kept.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from pipeline.results.w15_ma0a_killtest import score_per_view as S  # noqa: E402

RES = Path(__file__).resolve().parent
DATASETS = ["enveda_natural_products", "timsbench_plant_standards", "public_natural_products"]


def main() -> int:
    mols = S.load_dev04_molecules()
    mols = mols[mols["dataset"].isin(DATASETS)].reset_index(drop=True)
    cands = S.load_dev04_shortlist(mols)
    spec = S.load_dev04_spectra(mols)
    nv = spec.groupby(["dataset", "molecule_id"]).size()
    deep = nv[nv > 9]
    rng = np.random.default_rng(20261206)
    pick = [deep.index[i] for i in sorted(rng.choice(len(deep), size=min(40, len(deep)), replace=False))]
    items = []
    for ds, mid in pick:
        g = spec[(spec["dataset"] == ds) & (spec["molecule_id"] == mid)]
        recs = [{"mzs": np.asarray(r.ms2_mzs, np.float64), "intensities": np.asarray(r.ms2_normalized_intensities, np.float64),
                 "precursor_mz": float(r.precursor_mz), "adduct": str(r.adduct), "polarity": None,
                 "collision_energy_ev": r.collision_energy_ev, "view_idx": int(r.view_idx), "spectrum_id": str(r.spectrum_id)}
                for r in g.itertuples(index=False)]
        c = cands[(cands["dataset"] == ds) & (cands["molecule_id"] == mid)]
        items.append({"dataset": ds, "molecule_id": mid, "spectra": recs, "smiles": c["smiles"].astype(str).tolist(),
                      "rows": list(zip(c["key"].astype(str), c["orig_row"].astype(np.int64)))})
    secs: dict[str, list[float]] = {}
    for vmax in (3, 6, 9, 99, 99, 9, 6, 3):
        payload = {"shard": 0, "ckpt": str(S.CKPT_PATH),
                   "mols": [{**m, "spectra": m["spectra"][:vmax]} for m in items]}
        t0 = time.monotonic()
        res = S._score_shard(payload)
        secs.setdefault("all" if vmax == 99 else f"V<={vmax}", []).append(time.monotonic() - t0)
        print(vmax, round(secs["all" if vmax == 99 else f"V<={vmax}"][-1], 2), res["n_pairs"], flush=True)
    mean_v = float(np.mean([len(m["spectra"]) for m in items]))
    out = {
        "locks": {"casmi_files_read": 0, "sealed_1_3_read": False, "external_check_read": False, "folds": S.DEV_FOLDS},
        "n_molecules": len(items), "n_candidates": int(sum(len(m["smiles"]) for m in items)),
        "mean_views_all": mean_v, "max_views": int(max(len(m["spectra"]) for m in items)),
        "seconds_runs": secs, "seconds_median": {k: float(np.median(v)) for k, v in secs.items()},
        "torch_threads": 1,
    }
    base = out["seconds_median"]["V<=3"]
    out["ratio_to_V3"] = {k: v / base for k, v in out["seconds_median"].items()}
    (RES / "view_depth_timing.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out["seconds_median"]), json.dumps(out["ratio_to_V3"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
