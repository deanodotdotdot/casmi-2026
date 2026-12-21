"""Build the benchmark's query sets from the cleaned table (build/clean/combined.parquet).

Tier 1, timsTOF queries in three slices: `np` (every enveda-np-examples molecule), `tb` (every TIMS-Bench plant
spike-in molecule), `gnps` (train's gnps timsTOF uploads of molecules with Ertl NP-likeness > 0, at most 16
query spectra). Tier 2, off-instrument queries: COCONUT molecules with public spectra in at least two libraries,
queried with one library's Orbitrap or QTOF spectra (up to 8 per molecule), 3,000 of them drawn per mass bin to
the enveda-np-examples shape centred on the test's median mass, with [M+Cl]- and [M-H2O-H]- molecules added so
those adducts are represented. Queries carry the ten test adducts only and masses 157-1,159 Da.

The definitions (molecule and query ids, the frozen reference subsets for class1_k1/k3/k10, seed 0) are written to
benchmark/frozen/tier{1,2}.json on the first run and re-used afterwards; the derived tables go to build/benchmark/:
tier{t}_queries.parquet (the test.parquet schema), tier{t}_meta.parquet (provenance per query), tier{t}_answers.parquet
(one row per molecule with the answer and its slices), composition.json.

Run: .venv/bin/python -I benchmark/build.py
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from benchmark import BUILD, COMBINED, FROZEN, TEST_PARQUET  # noqa: E402
from clean.adducts import TEST_ADDUCTS  # noqa: E402
from clean.lookup import coconut_structures  # noqa: E402

SEED = 0
MASS_RANGE = (157.0, 1159.0)
TARGET_MEDIAN = 348.0
MASS_EDGES = [157, 220, 270, 310, 348, 400, 450, 550, 700, 1159.0001]
MAX_QUERY_SPECTRA = {1: 16, 2: 8}
N_TIER2 = 3000
TIER2_ADDUCT_BOOST = {"[M+Cl]-": 150, "[M-H2O-H]-": 100}
ENVEDA = {"enveda-180", "enveda-np-examples", "tims_bench:plant_spikein_lib"}
K_VALUES = (1, 3, 10)
META_COLUMNS = ["ingest_lib", "observation_key", "source_id", "molecule_key", "inchikey14", "normalized_smiles", "molecular_formula", "adduct",
                "ionization_mode", "instrument_type", "instrument_class", "precursor_mz", "precursor_error_ppm", "num_peaks", "collision_energy_ev"]


def sha(text: str, n: int) -> str:
    return hashlib.sha1(text.encode()).hexdigest()[:n]


def np_scorer():
    """RDKit's Contrib NP-likeness scorer (Ertl): smiles -> score."""
    from rdkit import Chem, RDConfig
    sys.path.append(os.path.join(RDConfig.RDContribDir, "NP_Score"))
    import npscorer
    model = npscorer.readNPModel()
    return lambda smi: float(npscorer.scoreMol(Chem.MolFromSmiles(smi), model))


def exact_masses(smiles_list) -> dict:
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt
    return {s: ExactMolWt(Chem.MolFromSmiles(s)) for s in set(smiles_list)}


def mass_bin(m: float) -> str:
    return "<348" if m < TARGET_MEDIAN else ">=348"


def refs_bucket(n: int) -> str:
    return "0" if n == 0 else "1-5" if n <= 5 else "6-50" if n <= 50 else ">50"


def pick_spectra(rows: pd.DataFrame, n_max: int, rng: np.random.Generator) -> pd.DataFrame:
    """Up to n_max rows, taken round-robin over adducts so that different adducts are represented first."""
    if len(rows) <= n_max:
        return rows
    order = []
    groups = {a: list(rng.permutation(g.index.to_numpy())) for a, g in rows.groupby("adduct")}
    while len(order) < n_max and any(groups.values()):
        for a in sorted(groups):
            if groups[a] and len(order) < n_max:
                order.append(groups[a].pop())
    return rows.loc[order]


def describe_molecules(mols: pd.DataFrame, table: pd.DataFrame, query_keys: set, coconut: dict, masses: dict) -> pd.DataFrame:
    """Answer rows: representative structure and the slices, from the molecule's rows in the table."""
    rows = table[table.molecule_key.isin(set(mols.index))]
    refs = rows[~rows.observation_key.isin(query_keys)]
    n_ref = refs.groupby("molecule_key").size()
    n_libs = refs.groupby("molecule_key").ingest_lib.nunique()
    classes = refs.groupby("molecule_key").instrument_class.agg(lambda s: "+".join(sorted(set(s))))
    out = mols.copy()
    out["n_reference_spectra"] = out.index.map(n_ref).fillna(0).astype(int)
    out["n_reference_libs"] = out.index.map(n_libs).fillna(0).astype(int)
    out["reference_classes"] = out.index.map(classes).fillna("")
    out["refs"] = out.n_reference_spectra.map(refs_bucket)
    out["in_coconut"] = out.inchikey14.isin(coconut)
    out["exact_mass"] = out.smiles.map(masses)
    out["mass_bin"] = out.exact_mass.map(mass_bin)
    return out


def tier1(table: pd.DataFrame, rng: np.random.Generator, coconut: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(answers, query rows) of tier 1."""
    test_adduct = table.adduct.isin(TEST_ADDUCTS)
    sources = {"np": table.ingest_lib == "enveda-np-examples", "tb": table.ingest_lib == "tims_bench:plant_spikein_lib",
               "gnps": (table.ingest_lib == "gnps") & (table.instrument_class == "timsTOF")}
    masses = exact_masses(table[(sources["np"] | sources["tb"] | sources["gnps"]) & test_adduct].normalized_smiles)  # every SMILES, tautomers included
    score = np_scorer()
    chosen, queries = [], []
    taken = set()
    for name in ("np", "tb", "gnps"):
        rows = table[sources[name] & test_adduct & ~table.molecule_key.isin(taken)]
        rep = rows.groupby("molecule_key").normalized_smiles.agg(lambda s: s.value_counts().index[0])
        mols = pd.DataFrame({"smiles": rep})
        mols["inchikey14"] = rows.drop_duplicates("molecule_key").set_index("molecule_key").inchikey14.reindex(mols.index)
        mols["molecular_formula"] = rows.drop_duplicates("molecule_key").set_index("molecule_key").molecular_formula.reindex(mols.index)
        mols["exact_mass"] = mols.smiles.map(masses)
        mols = mols[(mols.exact_mass >= MASS_RANGE[0]) & (mols.exact_mass <= MASS_RANGE[1])]
        if name == "gnps":
            mols["np_score"] = [score(s) for s in mols.smiles]
            n_q = rows.groupby("molecule_key").size()
            mols = mols[(mols.np_score > 0) & (mols.index.map(n_q) <= MAX_QUERY_SPECTRA[1])]
        else:
            mols["np_score"] = [score(s) for s in mols.smiles]
        mols["slice"] = name
        mols["query_lib"] = {"np": "enveda-np-examples", "tb": "tims_bench:plant_spikein_lib", "gnps": "gnps"}[name]
        for key, g in rows[rows.molecule_key.isin(mols.index)].groupby("molecule_key"):
            queries.append(pick_spectra(g, MAX_QUERY_SPECTRA[1], rng))
        chosen.append(mols)
        taken |= set(mols.index)
    answers = pd.concat(chosen)
    q = pd.concat(queries)
    answers = describe_molecules(answers, table, set(q.observation_key), coconut, masses)
    return answers, q


def tier2(table: pd.DataFrame, rng: np.random.Generator, coconut: dict, exclude: set, frozen: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(answers, query rows) of tier 2. With `frozen` (the committed definition) the answers are its molecules, with its
    query libraries and query spectra, described from the current table; the fresh draw is still made and its drift
    reported, because it moves whenever the table gains public rows (the admission of 28 October 2026 moved it by
    3,509 molecules) and the answers must follow the definition, not the draw."""
    public = table[~table.ingest_lib.isin(ENVEDA) & table.inchikey14.isin(coconut) & ~table.molecule_key.isin(exclude)]
    n_libs = public.groupby("molecule_key").ingest_lib.nunique()
    cand_keys = set(n_libs[n_libs >= 2].index)
    hi = public[public.molecule_key.isin(cand_keys) & public.adduct.isin(TEST_ADDUCTS) & public.instrument_class.isin(["Orbitrap", "QTOF"])]
    # the query library per molecule: the one with the most test-adduct high-resolution rows; the other libraries must keep >= 1 row
    per_lib = hi.groupby(["molecule_key", "ingest_lib"]).size().reset_index(name="n").sort_values(["molecule_key", "n", "ingest_lib"], ascending=[True, False, True])
    qlib = per_lib.drop_duplicates("molecule_key").set_index("molecule_key").ingest_lib
    all_rows = public[public.molecule_key.isin(qlib.index)]
    others = all_rows[all_rows.ingest_lib != all_rows.molecule_key.map(qlib)].groupby("molecule_key").size()
    qlib = qlib[qlib.index.isin(others.index)]
    masses = exact_masses(hi[hi.molecule_key.isin(qlib.index)].normalized_smiles)  # every SMILES, tautomers included
    rep = hi[hi.molecule_key.isin(qlib.index)].groupby("molecule_key").normalized_smiles.agg(lambda s: s.value_counts().index[0])
    mols = pd.DataFrame({"smiles": rep, "query_lib": qlib.reindex(rep.index)})
    first = hi.drop_duplicates("molecule_key").set_index("molecule_key")
    mols["inchikey14"] = first.inchikey14.reindex(mols.index)
    mols["molecular_formula"] = first.molecular_formula.reindex(mols.index)
    mols["exact_mass"] = mols.smiles.map(masses)
    mols = mols[(mols.exact_mass >= MASS_RANGE[0]) & (mols.exact_mass <= MASS_RANGE[1])].sort_index()
    # mass-stratified draw: the enveda-np-examples bin shape in each half around the test's median
    np_mass = pd.Series(exact_masses(table[table.ingest_lib == "enveda-np-examples"].drop_duplicates("molecule_key").normalized_smiles))
    e_counts, _ = np.histogram(np_mass, bins=MASS_EDGES)
    low = np.array(MASS_EDGES[:-1]) < TARGET_MEDIAN
    target = np.zeros(len(e_counts))
    for half in (low, ~low):
        target[half] = e_counts[half] / e_counts[half].sum() * (N_TIER2 / 2)
    mols["bin"] = np.digitize(mols.exact_mass, MASS_EDGES) - 1
    picks = []
    for b in range(len(e_counts)):
        in_bin = mols[mols.bin == b]
        n = min(int(round(target[b])), len(in_bin))
        picks.append(in_bin.iloc[rng.choice(len(in_bin), size=n, replace=False)])
    chosen = pd.concat(picks)
    short = N_TIER2 - len(chosen)
    if short > 0:  # bins without enough molecules: fill from the rest at random
        rest = mols[~mols.index.isin(chosen.index)]
        chosen = pd.concat([chosen, rest.iloc[rng.choice(len(rest), size=min(short, len(rest)), replace=False)]])
    # adduct boost: molecules whose query library has [M+Cl]- or [M-H2O-H]- spectra
    qrows = hi[hi.ingest_lib == hi.molecule_key.map(qlib)]
    for adduct, n in TIER2_ADDUCT_BOOST.items():
        have = sorted(set(qrows[qrows.adduct == adduct].molecule_key) & set(mols.index) - set(chosen.index))
        extra = [have[i] for i in rng.choice(len(have), size=min(n, len(have)), replace=False)] if have else []
        chosen = pd.concat([chosen, mols.loc[extra]])
    chosen = chosen.drop(columns="bin")
    if frozen is not None:
        fm = {m["molecule_key"]: m for m in frozen["molecules"].values()}
        print(f"tier 2: the fresh draw differs from the frozen definition by {len(set(fm) ^ set(chosen.index))} molecules; the frozen ones are described",
              file=sys.stderr, flush=True)
        chosen = mols.loc[sorted(fm)].drop(columns="bin")  # a KeyError here means a frozen molecule left the candidates
        chosen["query_lib"] = [fm[k]["query_lib"] for k in chosen.index]
    chosen["slice"] = "tier2"
    chosen["np_score"] = np.nan
    if frozen is not None:
        q = table[table.observation_key.isin({k for m in fm.values() for k in m["query_observation_keys"]})]
    else:
        queries = []
        for key, g in qrows[qrows.molecule_key.isin(chosen.index)].groupby("molecule_key"):
            queries.append(pick_spectra(g, MAX_QUERY_SPECTRA[2], rng))
        q = pd.concat(queries)
    answers = describe_molecules(chosen, table, set(q.observation_key), coconut, masses)
    return answers, q


def freeze(tier: int, answers: pd.DataFrame, queries: pd.DataFrame, table: pd.DataFrame, rng: np.random.Generator) -> dict:
    """The committed definition of a tier; re-used when it already exists (the build then only checks for drift)."""
    path = FROZEN / f"tier{tier}.json"
    if path.exists():
        old = json.loads(path.read_text())
        new_ids = {f"b{tier}_{sha(k, 8)}" for k in answers.index}
        drift = len(new_ids ^ set(old["molecules"]))
        print(f"tier {tier}: frozen definition exists ({len(old['molecules']):,} molecules); rebuilt set differs by {drift} molecules -> using the frozen one", file=sys.stderr)
        return old
    refs = table[table.molecule_key.isin(set(answers.index)) & ~table.observation_key.isin(set(queries.observation_key))]
    ref_keys = refs.groupby("molecule_key").observation_key.agg(list)
    mols = {}
    for key, row in answers.iterrows():
        rk = sorted(ref_keys.get(key, []))
        kept = {str(k): (rk if len(rk) <= k else sorted(rng.choice(rk, size=k, replace=False).tolist())) for k in K_VALUES}
        mols[f"b{tier}_{sha(key, 8)}"] = {"molecule_key": key, "slice": row["slice"], "query_lib": row["query_lib"],
                                          "query_observation_keys": sorted(queries[queries.molecule_key == key].observation_key), "references_kept": kept}
    out = {"tier": tier, "seed": SEED, "built_from": {"combined.parquet_rows": int(len(table))}, "molecules": mols}
    FROZEN.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=0, sort_keys=True) + "\n")
    return out


def write_tier(tier: int, frozen: dict, table: pd.DataFrame, answers: pd.DataFrame, peaks: pd.DataFrame) -> dict:
    """The derived tables of a tier from its frozen definition."""
    ids = {m["molecule_key"]: mid for mid, m in frozen["molecules"].items()}
    qkeys = {k: mid for mid, m in frozen["molecules"].items() for k in m["query_observation_keys"]}
    q = table[table.observation_key.isin(qkeys)].copy()
    q["molecule_id"] = q.observation_key.map(qkeys)
    q["spectrum_id"] = ["s_" + sha(k, 10) for k in q.observation_key]
    q = q.join(peaks.set_index("observation_key"), on="observation_key")
    q["instrument_type_orig"] = q.instrument_type
    if tier == 1:
        q["instrument_type"] = "timsTOF"
    q = q.sort_values(["molecule_id", "spectrum_id"])
    schema = pq.read_schema(TEST_PARQUET).remove_metadata()

    def column(name):
        typ = schema.field(name).type
        vals = q[name].tolist()
        if pa.types.is_list(typ):
            vals = [None if v is None or (isinstance(v, float) and np.isnan(v)) else [float(x) for x in v] for v in vals]
        elif pa.types.is_string(typ) or pa.types.is_large_string(typ):
            vals = [None if v is None or (isinstance(v, float) and np.isnan(v)) else str(v) for v in vals]
        return pa.array(vals, type=typ)
    pq.write_table(pa.table({n: column(n) for n in schema.names}, schema=schema), BUILD / f"tier{tier}_queries.parquet", compression="zstd")
    meta = q[["spectrum_id", "molecule_id", "observation_key", "source_id", "ingest_lib", "instrument_type_orig", "instrument_class", "adduct", "precursor_error_ppm", "num_peaks"]]
    meta.rename(columns={"instrument_type_orig": "instrument_type"}).to_parquet(BUILD / f"tier{tier}_meta.parquet", index=False)
    missing = set(ids) - set(answers.index)
    assert not missing, f"tier {tier}: {len(missing)} frozen molecules have no answer row"
    a = answers.loc[[k for k in answers.index if k in ids]].copy()
    a.insert(0, "molecule_id", a.index.map(ids))
    a.index.name = "molecule_key"
    a = a.reset_index()
    nq = q.groupby("molecule_id").size()
    a["n_query_spectra"] = a.molecule_id.map(nq).fillna(0).astype(int)
    a["adducts"] = a.molecule_id.map(q.groupby("molecule_id").adduct.agg(lambda s: ",".join(sorted(set(s)))))
    a["ion_modes"] = a.molecule_id.map(q.groupby("molecule_id").ionization_mode.agg(lambda s: "+".join(sorted(set(s)))))
    a = a.sort_values("molecule_id")
    a[["molecule_id", "smiles", "molecule_key", "inchikey14", "molecular_formula", "exact_mass", "slice", "query_lib", "n_query_spectra", "n_reference_spectra",
       "n_reference_libs", "reference_classes", "refs", "in_coconut", "np_score", "mass_bin", "adducts", "ion_modes"]].to_parquet(BUILD / f"tier{tier}_answers.parquet", index=False)
    comp = {"molecules": int(len(a)), "spectra": int(len(q)), "by_slice": a["slice"].value_counts().to_dict(), "by_refs": a["refs"].value_counts().to_dict(),
            "by_mass_bin": a["mass_bin"].value_counts().to_dict(), "in_coconut": int(a.in_coconut.sum()), "by_query_lib": a["query_lib"].value_counts().to_dict(),
            "spectra_by_adduct": q.adduct.value_counts().to_dict(), "spectra_by_instrument_class": q.instrument_class.value_counts().to_dict(),
            "spectra_per_molecule": {"median": float(nq.median()), "p90": float(nq.quantile(.9)), "max": int(nq.max())},
            "energies_known": float(q.collision_energy_ev.notna().mean()), "molecules_with_several_adducts": int((q.groupby("molecule_id").adduct.nunique() > 1).sum()),
            "exact_mass_quantiles": {k: round(float(a.exact_mass.quantile(p)), 1) for k, p in [("min", 0), ("p10", .1), ("median", .5), ("p90", .9), ("max", 1)]},
            "np_score_median": (round(float(a.np_score.median()), 2) if a.np_score.notna().any() else None),
            "reference_spectra_per_molecule": {"median": float(a.n_reference_spectra.median()), "p10": float(a.n_reference_spectra.quantile(.1)), "p90": float(a.n_reference_spectra.quantile(.9))}}
    return comp


def main() -> None:
    BUILD.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    table = pq.read_table(COMBINED, columns=META_COLUMNS).to_pandas()
    coconut = coconut_structures()
    print(f"combined table: {len(table):,} rows", file=sys.stderr, flush=True)
    a1, q1 = tier1(table, rng, coconut)
    print(f"tier 1: {len(a1):,} molecules, {len(q1):,} query spectra ({a1['slice'].value_counts().to_dict()})", file=sys.stderr, flush=True)
    frozen2 = FROZEN / "tier2.json"
    a2, q2 = tier2(table, rng, coconut, set(a1.index), json.loads(frozen2.read_text()) if frozen2.exists() else None)
    print(f"tier 2: {len(a2):,} molecules, {len(q2):,} query spectra", file=sys.stderr, flush=True)
    f1 = freeze(1, a1, q1, table, rng)
    f2 = freeze(2, a2, q2, table, rng)
    needed = {k for f in (f1, f2) for m in f["molecules"].values() for k in m["query_observation_keys"]}
    peaks = pq.read_table(COMBINED, columns=["observation_key", "ms2_mzs", "ms2_normalized_intensities", "base_peak_intensity", "collision_energy_orig",
                                             "collision_energy_orig_units"], filters=[("observation_key", "in", sorted(needed))]).to_pandas()
    comp = {"tier1": write_tier(1, f1, table, a1, peaks), "tier2": write_tier(2, f2, table, a2, peaks)}
    (BUILD / "composition.json").write_text(json.dumps(comp, indent=1) + "\n")
    (FROZEN / "exclude_keys.txt").write_text("\n".join(sorted({m["molecule_key"] for f in (f1, f2) for m in f["molecules"].values()})) + "\n")
    print(json.dumps(comp, indent=1))


if __name__ == "__main__":
    main()
