"""The failure study, part `spectrum`: per query spectrum, what each spectral scorer reads of it, for the shortlisted
candidates of one dataset's capture (spectrum_capture.py). Writes, under build/failure_study/spectrum/:

  <dataset>_spectra.parquet   one row per query spectrum: molecule_id, spectrum position in its molecule, adduct,
                              instrument, collision energies, precursor m/z, peaks as cleaned, fragment peaks (at or
                              above 1 % of the base peak and below the intact ion minus 1.5 Da), the intensity share
                              of the precursor peak and of the intact ion, the peaks the fragment scorer keeps and the
                              share of its weight on the intact ion (an [M+NH4]+, formate or chloride spectrum's
                              protonated or deprotonated molecule, which no fragment can explain), whether GLACIER's
                              term compares it, the ranker's adduct weight
  <dataset>_pairs.parquet     one row per (shortlisted candidate, query spectrum): the ranker's cosine of each checkpoint
                              and their mean, GLACIER's cosine (NaN when not compared), the fragment term of that spectrum
                              alone (frag computed over that one spectrum, equal centring, EPS 0.2)
  <dataset>_peaks.parquet     for each molecule whose answer is shortlisted: per usable spectrum and kept peak, the
                              explanation weight of the answer and of the candidate placed first, the peak's weight w
                              and its share of the raw intensity

The ranker's per-spectrum cosines are read from the three checkpoints' cosine caches (pair_cosine.npy); GLACIER's
simulations from the saved run's stores (read-only); the fragments are the pipeline's own (fragments.py).

  OMP_NUM_THREADS=1 .venv/bin/python -I pipeline/results/failure_study/scripts/spectrum_per_spectrum.py DATASET [PROCESSES]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from clean.adducts import ADDUCTS, norm_adduct  # noqa: E402
from pipeline.isomer_rank import fragments as F  # noqa: E402
from pipeline.isomer_rank import simulated  # noqa: E402
from pipeline.isomer_rank.contrastive import ADDUCT_WEIGHTS, DEFAULT_ADDUCT_WEIGHT  # noqa: E402
from pipeline.isomer_rank.cosine_cache import Cache  # noqa: E402
from pipeline.isomer_rank.fragment_term import EPS  # noqa: E402
from spectrum_capture import MAIN, OUT, SAVED, spectra_path  # noqa: E402

INTACT_LOSS = simulated.ION_LOSS  # the intact molecule's ion: [M+NH4]+ minus NH3, formate minus HCOOH, chloride minus HCl
PREC_TOL = 0.02  # Da: a peak within this of the precursor (or of the intact ion) is that ion


def spectra_table(path: Path, molecules: list[str]) -> pd.DataFrame:
    t = pq.read_table(path).to_pandas()
    t = t[t.molecule_id.isin(set(molecules))].copy()
    t["adduct"] = t.adduct.map(norm_adduct)
    t["position"] = t.groupby("molecule_id").cumcount()
    rows = []
    for r in t.itertuples(index=False):
        mz = np.asarray(r.ms2_mzs if r.ms2_mzs is not None else [], float)
        it = np.asarray(r.ms2_normalized_intensities if r.ms2_normalized_intensities is not None else [], float)
        p = float(r.precursor_mz)
        tot = it.sum() if len(it) else 0.0
        base = it.max() if len(it) else 0.0
        intact = p - INTACT_LOSS.get(r.adduct, 0.0)
        at_prec = np.abs(mz - p) <= PREC_TOL
        at_intact = np.abs(mz - intact) <= PREC_TOL
        frag_region = (mz <= intact - 1.5) & (it >= 0.01 * base) if len(mz) else np.zeros(0, bool)
        sp = F.spectrum_of(mz, it, p, r.adduct)
        intact_w = 0.0
        if sp is not None and r.adduct in INTACT_LOSS:
            intact_w = float(sp.w[np.abs(sp.mz - intact) <= PREC_TOL].sum())
        ce = r.collision_energy_ev
        ce = [float(x) for x in ce] if ce is not None and len(ce) else []
        rows.append({"molecule_id": r.molecule_id, "position": int(r.position), "adduct": r.adduct, "mode": "+" if ADDUCTS[r.adduct][0] > 0 else "-",
                     "instrument": r.instrument_type, "energies": ",".join(f"{x:g}" for x in ce) if ce else None,
                     "energy_max": max(ce) if ce else np.nan, "energy_min": min(ce) if ce else np.nan, "precursor_mz": p,
                     "n_peaks": int(len(mz)), "n_fragment_peaks": int(frag_region.sum()),
                     "precursor_share": float(it[at_prec].sum() / tot) if tot > 0 else np.nan,
                     "intact_share": float(it[at_intact].sum() / tot) if tot > 0 and r.adduct in INTACT_LOSS else np.nan,
                     "above_fragment_region_share": float(it[mz > intact - 1.5].sum() / tot) if tot > 0 else np.nan,
                     "fragment_scorer_peaks": int(len(sp.mz)) if sp is not None else 0, "fragment_scorer_intact_weight": intact_w,
                     "glacier_compared": r.adduct in simulated.FAMILY, "ranker_adduct_weight": float(ADDUCT_WEIGHTS.get(r.adduct, DEFAULT_ADDUCT_WEIGHT))})
    return pd.DataFrame(rows)


def main():
    ds = sys.argv[1]
    procs = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    t0 = time.time()
    saved = SAVED[ds]
    rec = json.loads((saved / "record.json").read_text())
    inp = rec["input"]
    spath = spectra_path(rec)
    cap = pd.read_parquet(OUT / f"{ds}_all.parquet")
    molecules = sorted(cap.molecule_id.unique())
    mol_code = {m: i for i, m in enumerate(molecules)}
    sm = pd.read_parquet(OUT / f"{ds}_smiles.parquet")
    cap["row"] = np.arange(len(cap))
    short = cap[cap.shortlisted].merge(sm, on=["molecule_id", "key"], how="left")
    print(f"[{ds}] {len(short):,} shortlisted rows of {short.molecule_id.nunique()} molecules", flush=True)

    # the spectra
    spec = spectra_table(spath, molecules)
    spec.to_parquet(OUT / f"{ds}_spectra.parquet", index=False)
    raw = pq.read_table(spath, columns=["molecule_id", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]).to_pandas()
    raw["adduct"] = raw.adduct.map(norm_adduct)
    raw["position"] = raw.groupby("molecule_id").cumcount()
    raw = raw.set_index(["molecule_id", "position"])
    print(f"[{ds}] {len(spec)} spectra ({time.time() - t0:.0f} s)", flush=True)

    # the ranker's cosine per (row, spectrum), each checkpoint
    caches = [Path(d) if Path(d).is_absolute() else MAIN / d for d in inp["cosines"]]
    out = {}
    for d in caches:
        c = Cache(d)
        name = d.parent.name
        cs = c.spectra.reset_index(drop=True)
        chk = raw.loc[list(zip(cs.molecule_id, cs.position))]
        if not (np.allclose(chk.precursor_mz.to_numpy(float), cs.precursor_mz.to_numpy(float)) and (chk.adduct.values == cs.adduct.values).all()):
            raise SystemExit(f"{d}: the cache's spectra are not the file's in (molecule, position)")
        rows_mol = c.row_molecules()
        row_start = np.searchsorted(rows_mol, np.arange(c.n_molecules + 1))
        npm = c.spectra_per_molecule.astype(np.int64)
        pair_start = np.r_[0, np.cumsum((row_start[1:] - row_start[:-1]) * npm)]
        r = short.row.to_numpy(np.int64)
        m = rows_mol[r]
        for pos in range(int(npm.max())):
            ok = npm[m] > pos
            idx = pair_start[m[ok]] + (r[ok] - row_start[m[ok]]) * npm[m[ok]] + pos
            v = np.full(len(r), np.nan)
            v[ok] = np.asarray(c.pair_cosine[idx], np.float64)
            out[(name, pos)] = v
        print(f"[{ds}] per-spectrum cosines of {name} ({time.time() - t0:.0f} s)", flush=True)
    names = [d.parent.name for d in caches]
    npos = max(p for _, p in out) + 1
    pairs = []
    for pos in range(npos):
        df = pd.DataFrame({"row": short.row.values, "molecule_id": short.molecule_id.values, "key": short.key.values, "position": pos})
        for n in names:
            df["cos_" + n] = out[(n, pos)]
        df["cos_mean"] = df[["cos_" + n for n in names]].mean(axis=1, skipna=False)
        pairs.append(df[np.isfinite(df["cos_" + names[0]])])
    pairs = pd.concat(pairs, ignore_index=True)

    # GLACIER's cosine per (row, spectrum)
    stores = [Path(d) for d in list(inp["simulations"]["stores"]) + [inp["simulations"]["cache"]]]
    stores = [d if d.is_absolute() else MAIN / d for d in stores]
    need = set(short.smiles.dropna())
    sims = simulated.store_lookup([d for d in stores if d.is_dir()], need, glacier_sha256=rec["config"]["simulated"]["glacier_sha256"])
    print(f"[{ds}] GLACIER simulations: {len(sims):,} of {len(need):,} structures from the stores ({time.time() - t0:.0f} s)", flush=True)
    comp = {}
    for (m, pos), r in raw.iterrows():
        if r.adduct in simulated.FAMILY:
            c = simulated.comparable(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz, r.adduct)
            if c is not None:
                comp[(m, pos)] = c
    g = np.full(len(pairs), np.nan)
    smiles_of_row = dict(zip(short.row.values, short.smiles.values))
    for i, (row, m, pos) in enumerate(zip(pairs.row.values, pairs.molecule_id.values, pairs.position.values)):
        c = comp.get((m, pos))
        s = smiles_of_row.get(row)
        if c is None or s not in sims:
            continue
        smz, sit = sims[s]
        g[i] = simulated.cosine(c[0], c[1], c[2], np.asarray(smz, float) + c[3], np.asarray(sit, float)) if len(smz) else 0.0
    pairs["glacier"] = g
    print(f"[{ds}] GLACIER per spectrum ({time.time() - t0:.0f} s)", flush=True)

    # the fragment term per spectrum, and the peaks of the answer and the first-placed candidate
    structs = F.structures(short.smiles.tolist(), processes=procs)
    st_of_row = dict(zip(short.row.values, structs))
    frag = np.full(len(pairs), np.nan)
    pair_index = {(r, p): i for i, (r, p) in enumerate(zip(pairs.row.values, pairs.position.values))}
    peaks = []
    for m, gm in short.groupby("molecule_id", sort=False):
        rows_m = gm.row.to_numpy()
        st = [st_of_row[r] for r in rows_m]
        valid = np.array([s is not None for s in st])
        fk = gm.formula_key.to_numpy()
        ans = np.flatnonzero(gm.is_answer.to_numpy())
        first = np.flatnonzero(gm["rank"].to_numpy() == 1)
        tables: dict = {}
        for pos in range(int(spec[spec.molecule_id == m].position.max()) + 1):
            r = raw.loc[(m, pos)]
            sp = F.spectrum_of(np.asarray(r.ms2_mzs, float), np.asarray(r.ms2_normalized_intensities, float), r.precursor_mz, r.adduct)
            if sp is None or not valid.any():
                continue
            E = F.explain(st, sp, tables)
            logE = np.log(EPS + E)
            fv = np.zeros(len(st))
            for k in np.unique(fk):
                v = np.flatnonzero((fk == k) & valid)
                if len(v):
                    fv[v] = (logE[v] - np.log(EPS + E[v].mean(axis=0))) @ sp.w
            for j, rr in enumerate(rows_m):
                i = pair_index.get((rr, pos))
                if i is not None:
                    frag[i] = fv[j]
            if len(ans) and len(first):
                a, w = ans[0], first[0]
                iso = np.flatnonzero((fk == fk[a]) & valid & (np.arange(len(st)) != a))
                mz_raw, it_raw = np.asarray(r.ms2_mzs, float), np.asarray(r.ms2_normalized_intensities, float)
                at = np.searchsorted(mz_raw, sp.mz)  # the kept peaks in the row (a cleaned row is sorted)
                if not np.allclose(mz_raw[np.minimum(at, len(mz_raw) - 1)], sp.mz):
                    raise SystemExit(f"{m} {pos}: the fragment scorer's peaks are not the row's")
                share = it_raw[at] / it_raw.sum()
                peaks.append(pd.DataFrame({"molecule_id": m, "position": pos, "mz": sp.mz, "w": sp.w, "intensity_share": share,
                                           "E_answer": E[a], "E_first": E[w], "answer_is_first": bool(a == w), "first_same_formula": bool(fk[w] == fk[a]),
                                           "n_isomers": len(iso),
                                           "E_isomers_max": E[iso].max(axis=0) if len(iso) else np.nan,
                                           "share_isomers_explaining": (E[iso] > 0).mean(axis=0) if len(iso) else np.nan}))
    pairs["frag"] = frag
    pairs.to_parquet(OUT / f"{ds}_pairs.parquet", index=False)
    if peaks:
        pd.concat(peaks, ignore_index=True).to_parquet(OUT / f"{ds}_peaks.parquet", index=False)
    print(f"[{ds}] wrote {len(pairs):,} pairs; {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
