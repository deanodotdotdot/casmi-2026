"""How different are GLACIER's simulated spectra of same-formula isomers? (a quick test, 12 November 2026)

Two readings, with one symmetric cosine (each spectrum's peaks at or above 0.5 % of its base peak and below its
[M+H]+ ion minus 1.5 Da, the 60 strongest, square-root intensities; peaks matched one to one within 0.01 Da or 15 ppm,
greedily by product):

1. Real isomer pairs of the cleaned library: molecules with the same formula, each with an [M+H]+ spectrum on the same
   instrument class (Orbitrap or QTOF) at one energy between 25 and 45 eV (the one closest to 35 per molecule). For each
   pair: the cosine of the two measured spectra, and of the two molecules' GLACIER simulations ([M+H]+, 35 eV, QTOF,
   simulated here). Beside them, per molecule, the measured spectrum against its own simulation and against its
   isomer's.
2. The simulated list (build/glacier/simulations/MH_35eV): structures of the same exact mass (to 1e-5 Da, the same
   formula) against each other; the same structure at 20 and 35 eV; and structures of different masses, as a floor.

  .venv/bin/python -I pipeline/results/glacier/scripts/isomer_similarity.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.dataset as ds  # noqa: E402

from clean.adducts import PROTON  # noqa: E402

OUT = ROOT / "pipeline" / "results" / "glacier" / "isomer_similarity.json"
SIM_DIR = ROOT / "build" / "glacier" / "simulations"
SCRATCH = ROOT / "build" / "glacier" / "isomer_similarity"
FLOOR, TOP, BELOW, TOL_DA, TOL_PPM = 0.005, 60, 1.5, 0.01, 15.0
N_FORMULAS, PER_FORMULA, SEED = 1500, 4, 0


def prep(mz, it, cut):
    mz, it = np.asarray(mz, np.float64), np.asarray(it, np.float64)
    ok = np.isfinite(mz) & np.isfinite(it) & (it > 0)
    mz, it = mz[ok], it[ok]
    if not len(mz):
        return None
    o = np.argsort(mz)
    mz, it = mz[o], it[o] / it.max()
    keep = (it >= FLOOR) & (mz <= cut)
    mz, it = mz[keep], it[keep]
    if not len(mz):
        return None
    if len(mz) > TOP:
        o = np.sort(np.argsort(-it, kind="stable")[:TOP])
        mz, it = mz[o], it[o]
    w = np.sqrt(it)
    return mz, w / np.linalg.norm(w)


def cos(a, b) -> float:
    if a is None or b is None:
        return np.nan
    (am, aw), (bm, bw) = a, b
    tol = np.maximum(TOL_DA, TOL_PPM * 1e-6 * am)
    lo, hi = np.searchsorted(bm, am - tol, "left"), np.searchsorted(bm, am + tol, "right")
    cnt = hi - lo
    if cnt.sum() == 0:
        return 0.0
    i = np.repeat(np.arange(len(am)), cnt)
    j = np.concatenate([np.arange(x, y) for x, y in zip(lo, hi) if y > x])
    prod = aw[i] * bw[j]
    used_i, used_j, s = np.zeros(len(am), bool), np.zeros(len(bm), bool), 0.0
    for k in np.lexsort((j, i, -prod)):
        if not used_i[i[k]] and not used_j[j[k]]:
            used_i[i[k]] = used_j[j[k]] = True
            s += prod[k]
    return float(s)


def summary(x) -> dict:
    x = np.asarray([v for v in x if np.isfinite(v)], np.float64)
    if not len(x):
        return {"n": 0}
    q = np.quantile(x, [0.1, 0.25, 0.5, 0.75, 0.9])
    return {"n": int(len(x)), "mean": round(float(x.mean()), 3), "p10": round(float(q[0]), 3), "p25": round(float(q[1]), 3), "median": round(float(q[2]), 3),
            "p75": round(float(q[3]), 3), "p90": round(float(q[4]), 3), "share_above_0.9": round(float((x > 0.9).mean()), 3), "share_below_0.5": round(float((x < 0.5).mean()), 3)}


def real_pairs(rng):
    t = ds.dataset(ROOT / "build" / "clean" / "combined.parquet").to_table(
        columns=["molecule_key", "normalized_smiles", "molecular_formula", "instrument_class", "collision_energy_ev", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"],
        filter=(pc.field("adduct") == "[M+H]+") & pc.field("instrument_class").isin(["Orbitrap", "QTOF"])).to_pandas()
    e = t["collision_energy_ev"].map(lambda v: float(v[0]) if v is not None and len(v) == 1 else np.nan)
    t = t[(e >= 25) & (e <= 45)].assign(ev=e[(e >= 25) & (e <= 45)])
    t["d"] = (t["ev"] - 35).abs()
    t = t.sort_values(["molecule_key", "instrument_class", "d"]).groupby(["molecule_key", "instrument_class"], sort=False).head(1)
    g = t.groupby(["molecular_formula", "instrument_class"])["molecule_key"].transform("nunique")
    t = t[g >= 2]
    groups = list(t.groupby(["molecular_formula", "instrument_class"], sort=True))
    pick = rng.choice(len(groups), min(N_FORMULAS, len(groups)), replace=False)
    rows, pairs = [], []
    for gi in np.sort(pick):
        (formula, inst), sub = groups[gi]
        sub = sub.iloc[rng.choice(len(sub), min(PER_FORMULA, len(sub)), replace=False)]
        base = len(rows)
        rows += sub.to_dict("records")
        for a in range(len(sub)):
            for b in range(a + 1, len(sub)):
                pairs.append((base + a, base + b))
    return rows, pairs, {"spectra_kept": int(len(t)), "formula_groups": len(groups), "groups_read": int(len(pick))}


def main() -> None:
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    rows, pairs, counts = real_pairs(rng)
    print(f"real: {len(rows):,} molecules, {len(pairs):,} isomer pairs ({time.time() - t0:.0f} s)", flush=True)
    # simulate them ([M+H]+, 35 eV, QTOF), as the simulated list was
    from pipeline.glacier import bulk
    keys = [f"r{i}" for i in range(len(rows))]
    smiles = [r["normalized_smiles"] for r in rows]
    directory = SCRATCH / "MH_35eV"
    bulk.simulate_list(keys, smiles, "[M+H]+", 35.0, directory, processes=8, threads=4)
    s = ds.dataset(sorted(str(p) for p in directory.glob("part-*.parquet"))).to_table(columns=["molecule_key", "mz", "intensity"]).to_pandas().set_index("molecule_key")
    print(f"simulated ({time.time() - t0:.0f} s)", flush=True)
    real, sim = [], []
    for i, r in enumerate(rows):
        cut = r["precursor_mz"] - BELOW
        real.append(prep(r["ms2_mzs"], r["ms2_normalized_intensities"], cut))
        k = keys[i]
        sim.append(prep(s.at[k, "mz"], s.at[k, "intensity"], cut) if k in s.index and len(s.at[k, "mz"]) else None)
    rr = np.array([cos(real[a], real[b]) for a, b in pairs])
    ss = np.array([cos(sim[a], sim[b]) for a, b in pairs])
    own = np.array([cos(real[i], sim[i]) for i in range(len(rows))])
    cross = np.array([v for a, b in pairs for v in (cos(real[a], sim[b]), cos(real[b], sim[a]))])
    ok = np.isfinite(rr) & np.isfinite(ss)
    from scipy.stats import spearmanr
    rho = spearmanr(rr[ok], ss[ok]).correlation if ok.sum() > 2 else None
    print(f"real pairs read ({time.time() - t0:.0f} s)", flush=True)

    # the simulated list: same-mass groups, energies, different masses
    st = ds.dataset(ROOT / "build" / "glacier" / "structures.parquet").to_table(columns=["molecule_key", "exact_mass", "order"]).to_pandas()
    st = st.sort_values("order").head(200_000)  # a seeded random sample of the list
    st["m"] = st["exact_mass"].round(5)
    multi = st[st.groupby("m")["molecule_key"].transform("size") >= 2]
    gkeys = list(multi.groupby("m", sort=True))
    gp = rng.choice(len(gkeys), min(N_FORMULAS, len(gkeys)), replace=False)
    want, sp = set(), []
    for gi in np.sort(gp):
        m, sub = gkeys[gi]
        ks = list(sub["molecule_key"].iloc[rng.choice(len(sub), min(PER_FORMULA, len(sub)), replace=False)])
        want.update(ks)
        sp += [(ks[a], ks[b], m) for a in range(len(ks)) for b in range(a + 1, len(ks))]
    other = list(st["molecule_key"].iloc[rng.choice(len(st), 2000, replace=False)])
    want.update(other)
    import pyarrow as pa

    def load(tag):
        d = ds.dataset(sorted(str(p) for p in (SIM_DIR / tag).glob("part-*.parquet"))).to_table(columns=["molecule_key", "mz", "intensity"], filter=pc.field("molecule_key").isin(pa.array(sorted(want)))).to_pandas()
        return d.set_index("molecule_key")
    s35, s20 = load("MH_35eV"), load("MH_20eV")
    mass = dict(zip(st["molecule_key"], st["exact_mass"]))

    def sp_of(store, k):
        if k not in store.index or not len(store.at[k, "mz"]):
            return None
        return prep(store.at[k, "mz"], store.at[k, "intensity"], mass[k] + PROTON - BELOW)
    iso = np.array([cos(sp_of(s35, a), sp_of(s35, b)) for a, b, _ in sp])
    energy = np.array([cos(sp_of(s20, k), sp_of(s35, k)) for k in other])
    diff = []
    for a, b in zip(other[0::2], other[1::2]):
        cut = min(mass[a], mass[b]) + PROTON - BELOW  # both below the lighter ion
        A, B = s35.at[a, "mz"] if a in s35.index else [], s35.at[b, "mz"] if b in s35.index else []
        if len(A) and len(B):
            diff.append(cos(prep(A, s35.at[a, "intensity"], cut), prep(B, s35.at[b, "intensity"], cut)))
    doc = {"what": "how alike GLACIER's simulated spectra of same-formula isomers are, beside measured spectra of the same pairs",
           "written": time.strftime("%Y-%m-%d %H:%M"), "cosine": {"floor": FLOOR, "top": TOP, "below_precursor": BELOW, "tol_da": TOL_DA, "tol_ppm": TOL_PPM, "sqrt": True},
           "real_library": {**counts, "molecules": len(rows), "isomer_pairs": len(pairs),
                            "measured_isomer_pair_cosine": summary(rr), "simulated_isomer_pair_cosine": summary(ss),
                            "spearman_measured_vs_simulated_pair_cosine": None if rho is None else round(float(rho), 3),
                            "measured_vs_own_simulation": summary(own), "measured_vs_isomer_simulation": summary(cross)},
           "simulated_list": {"sample": 200_000, "same_mass_groups_read": int(len(gp)), "isomer_pairs": len(sp),
                              "isomer_pair_cosine_35eV": summary(iso), "same_structure_20_vs_35eV": summary(energy),
                              "different_mass_pairs_35eV": summary(diff)},
           "seconds": round(time.time() - t0, 1)}
    OUT.write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps(doc, indent=1))


if __name__ == "__main__":
    main()
