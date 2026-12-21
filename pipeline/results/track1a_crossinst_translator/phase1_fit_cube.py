"""Phase 1, step 2 of the cross-instrument translator: fit the variant the pair study selected, for the cube.

  OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=4 nice -n 10 .venv/bin/python -I \
      pipeline/results/track1a_crossinst_translator/phase1_fit_cube.py

The variant is read from `phase1_pairs.json` ("selected"). Six fits, each on the pair groups after the training
exclusions (no key of Enveda natural products, TIMS Bench plant standards, Public natural products, the held-out list
or the frozen exclusion lists):

  - `all`: every allowed key; it translates for Enveda natural products and TIMS Bench plant standards;
  - `gnps_fold_<f>` for f in 0 to 4: every allowed key except the GNPS timsTOF stress keys of fold f; it translates
    for the GNPS timsTOF stress molecules of fold f only.

Each fit is a binned translator (a few hundred numbers) and is written, with its leakage counts, to
`cube_translators/<name>.json` beside this file. No cube read, no CASMI file.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "4")

import hashlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from pipeline.isomer_rank import crossinst_translator as CT  # noqa: E402
from pipeline.isomer_rank.reference import Reference  # noqa: E402
from pipeline.paths import INPUTS  # noqa: E402
from pipeline.results.track1a_crossinst_translator.phase1_pairs import N_O, N_T, SEED, load_table, log, peak_data, ragged, sample_rows  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "cube_translators"


def main() -> None:
    t0 = time.time()
    sel = json.loads((HERE / "phase1_pairs.json").read_text())["selected"]["variant"]
    if not (sel.startswith("keep_shared_") or sel.startswith("reweight_keep_") or sel == "reweight"):
        raise SystemExit(f"selected variant {sel!r} is not a binned translator; this script fits binned translators only")
    tau = float(sel.rsplit("_", 1)[1]) if sel != "reweight" else 0.0
    use_mult = not sel.startswith("keep_shared_")
    ref = Reference(INPUTS / "isomer_rank" / "reference")
    table = load_table(ref)
    meta = CT.RowMeta.from_table(ref.n, table.ref_row.to_numpy(), table.instrument_class.to_numpy(object), table.ingest_lib.to_numpy(object),
                                 table.adduct.to_numpy(object), table.energy_mean.to_numpy(), table.energy_count.to_numpy())
    excl = CT.training_exclusion_keys(ROOT)
    folds = CT.gnps_stress_keys_by_fold()
    g = CT.pair_groups(table, excl["banned"], excl["gnps_timstof_stress"])
    is_t = (table.instrument_class == "timsTOF") & table.ingest_lib.isin(CT.TIMSTOF_TRAIN_SOURCES) & (table.ref_row >= 0)
    is_o = table.instrument_class.isin(CT.SOURCE_INSTRUMENTS) & (table.ref_row >= 0)
    t_all, o_all = table[is_t], table[is_o]
    OUT_DIR.mkdir(exist_ok=True)
    fits = {"all": set()} | {f"gnps_fold_{f}": folds.get(f, set()) for f in ("0", "1", "2", "3", "4")}
    summary = {}
    for name, extra in fits.items():
        ga = CT.allowed_groups(g, excl["banned"], extra)
        gk = ga[["key", "adduct"]].rename(columns={"key": "molecule_key"})
        tr = sample_rows(t_all.merge(gk, on=["molecule_key", "adduct"]), N_T, SEED)
        orr = sample_rows(o_all.merge(gk, on=["molecule_key", "adduct"]), N_O, SEED + 1)
        t_by_g = {k: v.to_numpy(np.int64) for k, v in tr.groupby(["molecule_key", "adduct"]).ref_row}
        o_rows = orr.ref_row.to_numpy(np.int64)
        t_ptr, t_flat = ragged([t_by_g.get((k, a), np.zeros(0, np.int64)) for k, a in zip(orr.molecule_key, orr.adduct)])
        gidx, ptr, x_num, x_cat, pol = peak_data(ref, meta, o_rows)
        keep_t, lr_t, nm = CT.match_targets(ptr, gidx, t_ptr, t_flat, ref.peak_mz, ref.peak_intensity, ref.spectrum_peak_starts, ref.spectrum_precursor_mz)
        bt = CT.BinnedTranslator().fit(x_num, x_cat, pol, keep_t, lr_t, nm)
        keys = sorted(set(ga.key))
        leak = {"banned_keys_in_training": int(len(set(keys) & excl["banned"])), "excluded_fold_keys_in_training": int(len(set(keys) & extra)),
                "excluded_fold_keys": int(len(extra))}
        assert leak["banned_keys_in_training"] == 0 and leak["excluded_fold_keys_in_training"] == 0
        state = {"name": name, "variant": sel, "keep_threshold": tau, "use_multiplier": use_mult, "groups": int(len(ga)), "keys": int(len(keys)),
                 "training_keys_sha256": hashlib.sha256("\n".join(keys).encode()).hexdigest(), "orbitrap_qtof_spectra": int(len(o_rows)),
                 "fragment_peaks": int(len(gidx)), "leakage": leak, "binned": bt.state(),
                 "bins_with_survival_under_threshold": int((np.asarray(bt.survival) < tau).sum())}
        (OUT_DIR / f"{name}.json").write_text(json.dumps(state))
        summary[name] = {k: v for k, v in state.items() if k != "binned"}
        log(name, summary[name])
    (OUT_DIR / "fits.json").write_text(json.dumps({"seconds": round(time.time() - t0, 1), "fits": summary}, indent=1))
    log("done", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
