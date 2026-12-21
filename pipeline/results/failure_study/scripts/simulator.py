"""The failure study, part `models`: GLACIER measured by itself, against real [M+H]+ reference spectra.

For each molecule whose answer has [M+H]+ spectra in the reference library (build/isomer_rank/reference: the cleaned
table filed by key and adduct): the three datasets of the study, and a sample of Public natural products (whose answers
are library molecules), with each molecule's same-formula isomers (molecules.py's shortlisted isomers for the three
datasets; for Public natural products up to 99 of the answer formula's candidates that GLACIER's stores hold, drawn at
random with seed 0).

Per reference spectrum: GLACIER's cosine (the term's own comparison, simulated.py, the reference spectrum in the query's
place) and the entropy similarity (Li et al. 2021, with the low-entropy weighting) of the answer's simulation, the best
of the isomers' simulations, and the answer's place among the isomers by each. Per pair of reference spectra of the same
molecule (exact duplicates left out): the same two similarities between the two real spectra, both ways averaged.

  OMP_NUM_THREADS=4 .venv/bin/python -I pipeline/results/failure_study/scripts/simulator.py [N_PUBLIC]

Writes build/failure_study/models/simulator_refs.parquet and simulator_pairs.parquet.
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
import pyarrow.parquet as pq  # noqa: E402

from pipeline.evaluation import catalog  # noqa: E402
from pipeline.isomer_rank import simulated  # noqa: E402
from pipeline.isomer_rank.reference import Reference  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from capture import RUNS, OUT, absolute, MAIN  # noqa: E402

PNP_CANDIDATES = Path("/home/dean/mass-spec-exp-combined/build/evaluation_runs/branches/exp-combined/public_natural_products/up_to_3_spectra/"
                      "formula_to_isomer/candidates.parquet")
MAX_REFS = 8
LN4 = np.log(4.0)


def weighted(p: np.ndarray) -> np.ndarray:
    p = p / p.sum()
    s = -(p * np.log(p)).sum()
    if s < 3:
        p = p ** (0.25 + 0.25 * s)
        p = p / p.sum()
    return p


def match(mz1, w1, mz2, w2):
    """One-to-one greedy matching within max(TOL_DA, TOL_PPM), the strongest products first: index pairs."""
    tol = np.maximum(simulated.TOL_DA, simulated.TOL_PPM * 1e-6 * mz1)
    lo = np.searchsorted(mz2, mz1 - tol, "left")
    hi = np.searchsorted(mz2, mz1 + tol, "right")
    cnt = hi - lo
    if cnt.sum() == 0:
        return np.zeros(0, int), np.zeros(0, int)
    i = np.repeat(np.arange(len(mz1)), cnt)
    j = np.concatenate([np.arange(x, y) for x, y in zip(lo, hi) if y > x])
    prod = w1[i] * w2[j]
    o = np.lexsort((j, i, -prod))
    u1, u2, a, b = np.zeros(len(mz1), bool), np.zeros(len(mz2), bool), [], []
    for k in o:
        if not u1[i[k]] and not u2[j[k]]:
            u1[i[k]] = u2[j[k]] = True
            a.append(i[k])
            b.append(j[k])
    return np.array(a, int), np.array(b, int)


def entropy_sim(mz1, it1, mz2, it2) -> float:
    if len(mz1) == 0 or len(mz2) == 0 or it1.sum() <= 0 or it2.sum() <= 0:
        return 0.0
    p1, p2 = weighted(np.asarray(it1, float)), weighted(np.asarray(it2, float))
    a, b = match(mz1, p1, mz2, p2)
    h = lambda p: float(-(p[p > 0] * np.log(p[p > 0])).sum())  # noqa: E731
    m1, m2 = np.ones(len(p1), bool), np.ones(len(p2), bool)
    m1[a] = False
    m2[b] = False
    merged = np.concatenate([(p1[a] + p2[b]) / 2, p1[m1] / 2, p2[m2] / 2])
    return float(1.0 - (2 * h(merged) - h(p1) - h(p2)) / LN4)


def sim_side(cut, smz, sit):
    """A simulation (or a second real spectrum) as the term reads it: below the cut, its 100 strongest peaks."""
    smz, sit = np.asarray(smz, float), np.asarray(sit, float)
    keep = (smz <= cut) & (sit > 0)
    smz, sit = smz[keep], sit[keep]
    if len(smz) > simulated.SIMULATED_TOP:
        o = np.sort(np.argsort(-sit, kind="stable")[:simulated.SIMULATED_TOP])
        smz, sit = smz[o], sit[o]
    return smz, sit


def compare(q, smz, sit) -> tuple[float, float]:
    """(GLACIER's cosine, entropy similarity) of a comparable spectrum q (simulated.comparable) and a simulation."""
    cut, mz, w, shift = q
    if len(smz) == 0:
        return 0.0, 0.0
    c = simulated.cosine(cut, mz, w, np.asarray(smz, float) + shift, np.asarray(sit, float))
    a, b = sim_side(cut, np.asarray(smz, float) + shift, sit)
    return c, entropy_sim(mz, w ** 2, a, b)


def place(values: np.ndarray, i: int) -> tuple[float, float]:
    others = np.ones(len(values), bool)
    others[i] = False
    n = int(others.sum())
    hi = int((values[others] > values[i]).sum())
    tie = int((values[others] == values[i]).sum())
    return 1.0 + hi, (hi + 0.5 * tie) / n if n else np.nan


def molecule_sets(n_public: int, stores) -> list[dict]:
    """[{dataset, molecule_id, key, smiles, isomers: [(key, smiles)] with the answer first}]."""
    sets = []
    iso = pd.read_parquet(OUT / "isomers.parquet")
    for (ds, m), g in iso.groupby(["dataset", "molecule_id"], sort=False):
        a = g[g.is_answer].iloc[0]
        rest = g[~g.is_answer]
        sets.append({"dataset": ds, "molecule_id": m, "key": a.key, "smiles": a.smiles,
                     "isomers": [(a.key, a.smiles)] + list(zip(rest.key, rest.smiles))})
    if n_public:
        ans = catalog.answers("public_natural_products")[["case_id", "metric_key", "answer_smiles"]]
        ref = Reference(MAIN / "build/isomer_rank/reference")
        ki = ref.key_index(ans.metric_key.tolist())
        s0, s1 = ref.groups(ki, np.full(len(ki), ref.adduct_code["[M+H]+"]))
        ans = ans[(s1 - s0) >= 1].sample(frac=1.0, random_state=0).head(n_public)
        c = pq.read_table(PNP_CANDIDATES, columns=["molecule_id", "key", "smiles", "formula_key"],
                          filters=[("molecule_id", "in", ans.case_id.tolist())]).to_pandas()
        fk = c.merge(ans, left_on=["molecule_id", "key"], right_on=["case_id", "metric_key"])[["molecule_id", "formula_key"]]
        c = c.merge(fk, on=["molecule_id", "formula_key"])
        held = simulated.store_lookup(stores, set(c.smiles))
        c = c[c.smiles.isin(set(held))]
        rng = np.random.default_rng(0)
        for r in ans.itertuples(index=False):
            g = c[(c.molecule_id == r.case_id) & (c.key != r.metric_key)]
            if len(g) > 99:
                g = g.iloc[np.sort(rng.choice(len(g), 99, replace=False))]
            a = c[(c.molecule_id == r.case_id) & (c.key == r.metric_key)]
            smi = a.smiles.iloc[0] if len(a) else r.answer_smiles
            sets.append({"dataset": "public_natural_products", "molecule_id": r.case_id, "key": r.metric_key, "smiles": smi,
                         "isomers": [(r.metric_key, smi)] + list(zip(g.key, g.smiles))})
    return sets


def main():
    n_public = int(sys.argv[1]) if len(sys.argv) > 1 else 600
    t0 = time.time()
    rec = json.loads((RUNS["casmi2022_transfer"] / "record.json").read_text())
    sims = rec["input"]["simulations"]
    stores = [simulated.CACHE] + [absolute(d) for d in list(sims["stores"]) + [sims["cache"]] if absolute(d).is_dir()]
    sha = rec["config"]["simulated"]["glacier_sha256"]
    sets = molecule_sets(n_public, stores)
    print(f"{len(sets)} molecules ({time.time() - t0:.0f} s)", flush=True)
    ref = Reference(MAIN / "build/isomer_rank/reference")
    keys = [s["key"] for s in sets]
    ki = ref.key_index(keys)
    s0, s1 = ref.groups(ki, np.full(len(ki), ref.adduct_code["[M+H]+"]))
    sets = [dict(s, refs=list(range(a, b))) for s, a, b in zip(sets, s0, s1) if b > a]
    print(f"{len(sets)} molecules with an [M+H]+ reference spectrum of the answer", flush=True)
    # energies and instruments of the reference spectra, from the cleaned table
    want = sorted({i for s in sets for i in s["refs"]})
    obs = np.asarray(ref.spectrum_observation_key)[want].astype(str)
    meta = pq.read_table(MAIN / "build/clean/combined.parquet", columns=["observation_key", "collision_energy_ev", "instrument_class", "ingest_lib"],
                         filters=[("observation_key", "in", obs.tolist())]).to_pandas().drop_duplicates("observation_key").set_index("observation_key")
    meta_of = {i: o for i, o in zip(want, obs)}
    meta["energy"] = [float(np.mean(e)) if e is not None and len(np.atleast_1d(e)) else np.nan for e in meta.collision_energy_ev]
    meta["stepped"] = [e is not None and len(np.atleast_1d(e)) > 1 for e in meta.collision_energy_ev]
    meta["instrument_class"] = meta.instrument_class.fillna("not recorded")
    print(f"reference metadata for {len(meta):,} of {len(want):,} spectra ({time.time() - t0:.0f} s)", flush=True)
    need = {smi for s in sets for _, smi in s["isomers"]}
    held = simulated.store_lookup(stores, need, glacier_sha256=sha)
    missing = sorted(need - set(held))
    if missing:
        from pipeline.glacier import CHECKPOINT
        simulated.CACHE.mkdir(parents=True, exist_ok=True)
        keys_of = {smi: k for s in sets for k, smi in s["isomers"]}
        made, counts = simulated.simulate_missing(missing, CHECKPOINT, sha, processes=1, threads=4, log=print,
                                                  cache=simulated.usable_cache(simulated.CACHE), keys=keys_of)
        held.update(made)
        print(f"simulated {len(missing)}: {counts}", flush=True)
    rng = np.random.default_rng(0)
    rows, pairs = [], []
    for s in sets:
        refs = s["refs"]
        if len(refs) > MAX_REFS:
            refs = sorted(rng.choice(refs, MAX_REFS, replace=False).tolist())
        spec = []
        for r in refs:
            a, b = int(ref.spectrum_peak_starts[r]), int(ref.spectrum_peak_starts[r + 1])
            mz, it = np.asarray(ref.peak_mz[a:b]), np.asarray(ref.peak_intensity[a:b])
            q = simulated.comparable(mz, it, float(ref.spectrum_precursor_mz[r]), "[M+H]+")
            if q is not None:
                spec.append((r, q, mz, it))
        sm = [held.get(smi, (np.zeros(0), np.zeros(0))) for _, smi in s["isomers"]]
        for r, q, mz, it in spec:
            vals = np.array([compare(q, a, b) for a, b in sm])
            o = meta_of[r]
            e = meta.energy.get(o, np.nan) if o in meta.index else np.nan
            row = {"dataset": s["dataset"], "molecule_id": s["molecule_id"], "observation_key": o, "energy_ev": e,
                   "stepped_energy": bool(meta.stepped.get(o, False)) if o in meta.index else False,
                   "instrument_class": meta.instrument_class.get(o) if o in meta.index else None,
                   "ingest_lib": meta.ingest_lib.get(o) if o in meta.index else None, "n_isomers": len(sm),
                   "answer_simulated": len(sm[0][0]) > 0, "cos_answer": vals[0, 0], "ent_answer": vals[0, 1]}
            if len(sm) > 1:
                row.update(cos_best_isomer=vals[1:, 0].max(), ent_best_isomer=vals[1:, 1].max())
                row["cos_place"], row["cos_pct"] = place(vals[:, 0], 0)
                row["ent_place"], row["ent_pct"] = place(vals[:, 1], 0)
            rows.append(row)
        for i in range(len(spec)):
            for j in range(i + 1, len(spec)):
                (ri, qi, mzi, iti), (rj, qj, mzj, itj) = spec[i], spec[j]
                if len(mzi) == len(mzj) and np.allclose(mzi, mzj, atol=1e-4) and np.allclose(iti / iti.max(), itj / itj.max(), atol=1e-3):
                    continue  # an exact duplicate (one spectrum in two libraries)
                cij, eij = compare(qi, mzj, itj)
                cji, eji = compare(qj, mzi, iti)
                gi = lambda r, c: meta[c].get(meta_of[r]) if meta_of[r] in meta.index else None  # noqa: E731
                pairs.append({"dataset": s["dataset"], "molecule_id": s["molecule_id"], "cos": (cij + cji) / 2, "ent": (eij + eji) / 2,
                              "energy_i": gi(ri, "energy"), "energy_j": gi(rj, "energy"), "instrument_i": gi(ri, "instrument_class"),
                              "instrument_j": gi(rj, "instrument_class")})
    pd.DataFrame(rows).to_parquet(OUT / "simulator_refs.parquet", index=False)
    pd.DataFrame(pairs).to_parquet(OUT / "simulator_pairs.parquet", index=False)
    print(f"wrote {len(rows):,} reference rows and {len(pairs):,} pairs ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
