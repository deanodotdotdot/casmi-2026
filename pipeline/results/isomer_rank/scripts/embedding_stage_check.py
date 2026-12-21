"""The stage run end to end with the set ranker-glacier-fragments-analogues-embedding on one evaluation dataset, library
off, with the inputs of the default set's reading (the branch pubchem-only-share's runs), and its places and terms set
against the harness (embedding_analogues.py) molecule by molecule.

  .venv/bin/python -I pipeline/results/isomer_rank/scripts/embedding_stage_check.py DATASET --library DIR

Writes build/isomer_rank/embedding_stage_check/<dataset>/ (the stage's output) and adds the comparison to
pipeline/results/isomer_rank/embedding_analogues.json (`stage_check`). GLACIER's simulations are read from this box's
stores and the pubchem-only-share branch's cache, never appended to.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.isomer_rank import REFERENCE_DIR, stage  # noqa: E402
from pipeline.paths import INPUTS  # noqa: E402
from pipeline.results.isomer_rank.scripts import embedding_analogues as H  # noqa: E402

STORES = [INPUTS / "glacier/simulations/MH_35eV", INPUTS / "simulated_feature/simulations/MH_35eV", INPUTS / "glacier/isomers/simulations/MH_35eV",
          Path("/home/dean/mass-spec-pubchem-only-share/build/glacier/cache/MH_35eV"), INPUTS / "glacier/cache/MH_35eV"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dataset")
    ap.add_argument("--library", required=True)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--reuse", action="store_true", help="read the stage's output of an earlier run of this check")
    a = ap.parse_args()
    ds = a.dataset
    run = H.TREE / ds / H.VIEW
    old = json.loads((H.run_dir(ds) / "record.json").read_text())
    out = ROOT / "build" / "isomer_rank" / "embedding_stage_check" / ds
    t0 = time.time()
    rec = json.loads((out / "record.json").read_text()) if a.reuse and (out / "record.json").exists() else stage.run(run / "formula_to_isomer", old["input"]["spectra"], out, reference=None, hide=None, weights=H.NEW_SET, cosines=old["input"]["cosines"],
                    threads=a.threads, processes=a.threads, analogue_reference=REFERENCE_DIR, analogue_hide=run / "hide_noref.parquet", structures=None,
                    simulations=[d for d in STORES if d.is_dir()], simulation_cache=False, embedding_library=a.library,
                    log=lambda s: print(f"[{ds}] {s}", flush=True))
    seconds = round(time.time() - t0, 1)
    new = pq.read_table(out / "ranked.parquet").to_pandas()
    base = pq.read_table(H.run_dir(ds) / "ranked.parquet").to_pandas()
    # the default set's terms must be unchanged: every column but the analogue column and the score, on the rows of both
    m = new.merge(base, on=["molecule_id", "key"], suffixes=("", "_base"))
    same = {c: float(np.nanmax(np.abs(m[c].to_numpy(float) - m[f"{c}_base"].to_numpy(float)))) for c in ("prior", "formula", "spectral", "fragment", "simulated")}
    stage_emb = (m.analogue - m.analogue_base).to_numpy()
    # the harness: the same molecules, its term at the chosen weight
    r = json.loads(H.RECORD.read_text())
    v, w = r["chosen"]["variant"], r["chosen"]["theta_all"][0]
    d, mols = H._load(ds)  # not the harness's pickle (its classes are pickled under the harness's __main__)
    harness = {}
    places = []
    acc = {mm.id: mm for mm in mols if isinstance(mm, H.Molecule)}
    for mid, g in m.groupby("molecule_id"):
        if mid not in acc:
            continue
        mm = acc[mid]
        t = pd.Series(w * mm.term(v), index=base[base.molecule_id == mid].sort_values("rank").key.to_numpy())
        harness.update({(mid, k): x for k, x in t.items()})
    h = np.array([harness.get((a_, b_), np.nan) for a_, b_ in zip(m.molecule_id, m.key)])
    ok = ~np.isnan(h)
    diff = np.abs(stage_emb[ok] - h[ok])
    # the answer's place in the stage's run against the harness's
    for mm in mols:
        if not isinstance(mm, H.Molecule):
            continue
        hp = mm.places(mm.score + w * mm.term(v))["nolib"]
        g = new[new.molecule_id == mm.id].sort_values("rank")
        acc_keys = {k for k, x in zip(base[base.molecule_id == mm.id].sort_values("rank").key, mm.acc) if x}
        sp = next((int(rk) for k, rk in zip(g.key, g["rank"]) if k in acc_keys), np.nan)
        places.append((mm.id, hp, sp))
    p = pd.DataFrame(places, columns=["molecule_id", "harness", "stage"])
    both = p.dropna()
    res = {"dataset": ds, "library": a.library, "seconds": seconds, "stage_timing": rec.get("timing_s") or rec.get("seconds"),
           "default_terms_largest_difference": same, "rows_compared": int(ok.sum()),
           "e_times_emb_stage_minus_harness": {"median_abs": float(np.median(diff)), "max_abs": float(diff.max()), "share_within_1e-6": float((diff < 1e-6).mean())},
           "answer_place_library_off": {"molecules": int(len(p)), "same_place": int((both.harness == both.stage).sum()), "compared": int(len(both)),
                                        "mrr25_harness": float(np.where(p.harness <= 25, 1 / p.harness, 0).mean()),
                                        "mrr25_stage": float(np.where(p.stage <= 25, 1 / p.stage, 0).mean())}}
    r = json.loads(H.RECORD.read_text())
    r.setdefault("stage_check", {})[ds] = res
    H.RECORD.write_text(json.dumps(r, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
