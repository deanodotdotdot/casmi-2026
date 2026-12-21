"""The class-3 pool probe (results/rankers/class3pool/README.md): would the GNPS multiplex synthesis libraries, used as
a pool of candidate structures, cover the molecules in no database (the class-3 proxy)?

Three stages, each cached under build/rankers/class3pool/:
  parse  the MGFs of data/gnps_multiplex/ with clean.readers (iter_mgf, mgf_fields): one row per entry with its
         structure strings, name, adduct, precursor m/z and spectrum id (entries_<set>.parquet); the per-file entry
         counts against the GNPS2 API's spectra_count (gnps2_libraries.json, in the same directory)
  key    every distinct structure string (the SMILES, else the InChI through RDKit) keyed by the scorer's own
         benchmark.scorer.key_and_composition, plus the plain InChIKey first block, exact mass and formula
         (structures_<set>.parquet); the shared key cache is not touched
  count  pool membership (build/pool/pool.parquet, by metric key or InChIKey first block), coverage of the benchmark's
         answer sets by metric key, the chemistry of the covered class-3 proxy by SMARTS, and the crowding of 5 ppm
         windows; results/rankers/class3pool/counts_<set>.json and proxy_coverage_<set>.csv

  .venv/bin/python -I rankers/class3pool/probe.py --set filtered [--stage parse,key,count] [--processes 8]

Files under data/ are read as data only (text parsed by clean.readers; JSON by the json module).
"""
from __future__ import annotations

import os
import argparse
import json
import re
import subprocess
import sys
import time
from multiprocessing import get_context
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent.parent
DATA = ROOT / "data" / "gnps_multiplex"
BUILD = ROOT / "build" / "rankers" / "class3pool"
RESULTS = ROOT / "results" / "rankers" / "class3pool"
POOL = ROOT / "build" / "pool" / "pool.parquet"
BENCH_BUILD = ROOT / "build" / "benchmark"
FINAL_SLICE = ROOT / "benchmark" / "frozen" / "final_slice_t1.txt"
CASMI = ROOT / "results" / "benchmark" / "casmi2022" / "molecules.csv"
POOL_COVERAGE = ROOT / "results" / "pool" / "coverage.json"
MASS_LO, MASS_HI = 157.0, 1159.0  # the hidden test's range (README.md)
PPM = 5.0
SETS = {"filtered": [f"MULTIPLEX-SYNTHESIS-LIBRARY-FILTERED-PARTITION-{i}" for i in (1, 2, 3, 4)],
        "all": [f"MULTIPLEX-SYNTHESIS-LIBRARY-ALL-PARTITION-{i}" for i in (1, 2, 3, 4, 5, 6)]}
ISOMERS = re.compile(r"known isomers:\s*(\d+)")

# Conjugate families of the covered proxy molecules (non-exclusive patterns, then one exclusive family by FAMILY_ORDER).
SMARTS = {
    "steroid core": "[#6]1~[#6]~[#6]~[#6]2~[#6](~[#6]~1)~[#6]~[#6]~[#6]1~[#6]~2~[#6]~[#6]~[#6]2~[#6]~[#6]~[#6]~[#6]~1~2",
    "acyclic secondary amide": "[CX3;!R](=O)[NX3;H1;!R]",
    "N-acyl amino acid": "[CX3](=O)[NX3;H1][CX4][CX3](=O)[OX2H1,OX1-]",
    "glycine conjugate": "[CX3](=O)[NX3;H1][CH2][CX3](=O)[OX2H1,OX1-]",
    "taurine conjugate": "[CX3](=O)[NX3;H1][CH2][CH2]S(=O)(=O)[OX2H1,OX1-]",
    "acyclic ester": "[CX3;!R](=O)[OX2;!R][#6]",
    "aryl or enol ester": "[CX3;!R](=O)[OX2;!R][c,$(C=C)]",
    "fatty chain (8 acyclic C)": "[C;!R]~[C;!R]~[C;!R]~[C;!R]~[C;!R]~[C;!R]~[C;!R]~[C;!R]",
    "acyl carnitine": "[NX4+](C)(C)(C)C[CH1](CC(=O)[OX2H1,OX1-])OC(=O)",
    "free carboxylic acid": "[CX3](=O)[OX2H1,OX1-]",
    "primary amine": "[NX3;H2][CX4]",
    "indole": "c1ccc2[nH]ccc2c1",
    "phenol": "c[OX2H1]",
}


def families(mol, patterns: dict) -> tuple[list[str], str]:
    """The SMARTS that match a molecule, and its one family: steroid conjugates first, then carnitines, N-acyl amino
    acids, other amides, fatty-acid esters, other esters, other."""
    hit = [name for name, p in patterns.items() if mol.HasSubstructMatch(p)]
    h = set(hit)
    amide, ester, fatty = "acyclic secondary amide" in h, "acyclic ester" in h, "fatty chain (8 acyclic C)" in h
    if "steroid core" in h:
        fam = ("steroid amide of an amino acid" if "N-acyl amino acid" in h or "taurine conjugate" in h else
               "steroid amide of another amine" if amide else "steroid ester" if ester else "steroid, other")
    elif "acyl carnitine" in h:
        fam = "acyl carnitine"
    elif "N-acyl amino acid" in h or "taurine conjugate" in h:
        fam = "N-acyl amino acid (fatty acyl)" if fatty else "N-acyl amino acid (other acyl)"
    elif amide:
        fam = "N-acyl amine (fatty acyl)" if fatty else "N-acyl amine (other acyl)"
    elif ester:
        fam = "fatty-acid ester" if fatty else "other ester"
    else:
        fam = "other"
    return hit, fam


# ------------------------------------------------------------------------------------------------------------ parse

def parse_file(name: str) -> pd.DataFrame:
    from clean.readers import iter_mgf, mgf_fields, read_text
    rows = []
    for i, (meta, _peaks) in enumerate(iter_mgf(read_text(DATA / f"{name}.mgf"))):
        f = mgf_fields(meta)
        m = ISOMERS.search(f["name"] or "")
        rows.append({"file": name, "index": i, "spectrum_id": meta.get("SPECTRUMID"), "name": f["name"], "smiles": f["smiles"],
                     "inchi": f["inchi"], "inchikey": f["inchikey"], "adduct": f["adduct"], "precursor_mz": f["precursor_mz"],
                     "polarity": f["polarity"], "known_isomers": int(m.group(1)) if m else None})
    return pd.DataFrame(rows)


def stage_parse(which: str, processes: int) -> dict:
    t0 = time.time()
    names = SETS[which]
    with get_context("spawn").Pool(min(processes, len(names))) as pool:
        parts = pool.map(parse_file, names)
    entries = pd.concat(parts, ignore_index=True)
    BUILD.mkdir(parents=True, exist_ok=True)
    entries.to_parquet(BUILD / f"entries_{which}.parquet", index=False)
    api = {e["name"]: e["spectra_count"] for e in json.loads((DATA / "gnps2_libraries.json").read_text())}
    per_file = {n: {"entries": int((entries["file"] == n).sum()), "api_spectra_count": api.get(n)} for n in names}
    out = {"entries": int(len(entries)), "per_file": per_file, "all_files_match_api": all(v["entries"] == v["api_spectra_count"] for v in per_file.values()),
           "with_smiles": int(entries["smiles"].notna().sum()), "with_inchi": int(entries["inchi"].notna().sum()),
           "with_inchi_only": int((entries["smiles"].isna() & entries["inchi"].notna()).sum()),
           "with_neither": int((entries["smiles"].isna() & entries["inchi"].isna()).sum()),
           "polarity": entries["polarity"].value_counts(dropna=False).to_dict(),
           "known_isomers": {str(k): int(v) for k, v in entries["known_isomers"].value_counts(dropna=False).sort_index().items()},
           "seconds": round(time.time() - t0)}
    print(json.dumps(out, indent=1), flush=True)
    return out


# -------------------------------------------------------------------------------------------------------------- key

def key_one(item: tuple[str, str]) -> dict:
    """One structure string ('smiles' or 'inchi', value): the scorer's metric key and composition, the plain InChIKey
    first block, the exact mass, formula and formal charge, and the SMILES the key was computed from."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors
    from benchmark.scorer import key_and_composition
    RDLogger.DisableLog("rdApp.*")
    kind, value = item
    out = {"kind": kind, "value": value, "smiles": None, "metric_key": None, "composition": None, "block": None, "exact_mass": None,
           "formula": None, "charge": None}
    try:
        mol = Chem.MolFromSmiles(value) if kind == "smiles" else Chem.MolFromInchi(value)
    except Exception:  # noqa: BLE001
        mol = None
    if mol is None:
        return out
    smiles = value if kind == "smiles" else Chem.MolToSmiles(mol)
    key, comp = key_and_composition(smiles)
    try:
        block = Chem.MolToInchiKey(mol)[:14] or None
    except Exception:  # noqa: BLE001
        block = None
    out.update(smiles=smiles, metric_key=key, composition=comp, block=block, exact_mass=float(rdMolDescriptors.CalcExactMolWt(mol)),
               formula=rdMolDescriptors.CalcMolFormula(mol), charge=int(Chem.GetFormalCharge(mol)))
    return out


def stage_key(which: str, processes: int) -> dict:
    t0 = time.time()
    e = pd.read_parquet(BUILD / f"entries_{which}.parquet")
    e["kind"] = np.where(e["smiles"].notna(), "smiles", np.where(e["inchi"].notna(), "inchi", None))
    e["value"] = e["smiles"].where(e["smiles"].notna(), e["inchi"])
    todo = sorted({(k, v) for k, v in zip(e["kind"], e["value"]) if k is not None})
    with get_context("spawn").Pool(processes) as pool:
        keyed = pd.DataFrame(pool.map(key_one, todo, chunksize=200))
    keyed.to_parquet(BUILD / f"strings_{which}.parquet", index=False)
    e = e.merge(keyed, on=["kind", "value"], how="left", suffixes=("", "_keyed"))
    ok = e["metric_key"].notna()
    # one row per metric key: the first entry's SMILES (by file and index) as its representative
    g = e[ok].sort_values(["file", "index"]).groupby("metric_key", sort=True)
    s = g.agg(smiles=("smiles_keyed", "first"), block=("block", "first"), exact_mass=("exact_mass", "first"), formula=("formula", "first"),
              charge=("charge", "first"), composition=("composition", "first"), entries=("index", "size"), name=("name", "first"),
              files=("file", lambda x: ";".join(sorted(set(x)))), strings=("value", "nunique")).reset_index()
    s.to_parquet(BUILD / f"structures_{which}.parquet", index=False)
    out = {"distinct_strings": len(todo), "strings_unparsed": int(keyed["smiles"].isna().sum()), "strings_without_key": int((keyed["smiles"].notna() & keyed["metric_key"].isna()).sum()),
           "entries_keyed": int(ok.sum()), "entries_without_key": int((~ok).sum()), "structures": int(len(s)),
           "structures_in_range": int(((s["exact_mass"] >= MASS_LO) & (s["exact_mass"] <= MASS_HI)).sum()),
           "structures_charged": int((s["charge"] != 0).sum()), "seconds": round(time.time() - t0)}
    print(json.dumps(out, indent=1), flush=True)
    return out


# ------------------------------------------------------------------------------------------------------------ count

def answer_sets() -> dict[str, pd.DataFrame]:
    """The benchmark's answer sets: molecule_id, metric key, exact mass (tier 1 over the dev set only)."""
    from benchmark.merge_build_report import would_be_tiers
    t1 = pd.read_parquet(BENCH_BUILD / "tier1_answers.parquet", columns=["molecule_id", "molecule_key", "smiles", "exact_mass", "slice"])
    t1["molecule_id"] = t1["molecule_id"].astype(str)
    final = {ln.strip() for ln in FINAL_SLICE.read_text().splitlines() if ln.strip() and not ln.startswith("#")}
    t1["would_be"] = t1["molecule_id"].map(would_be_tiers())
    dev = t1[~t1["molecule_id"].isin(final)]
    t2 = pd.read_parquet(BENCH_BUILD / "tier2_answers.parquet", columns=["molecule_id", "molecule_key", "smiles", "exact_mass"])
    c = pd.read_csv(CASMI, dtype={"numbers": str})
    c = c.rename(columns={"numbers": "molecule_id", "metric_key": "molecule_key"})
    new = c[~c["in_cleaned_table"]]
    sets = {"tier 1 dev, would-be 3 (the class-3 proxy)": dev[dev["would_be"] == "3"], "tier 1 dev, would-be A": dev[dev["would_be"] == "A"],
            "tier 1 dev, would-be B": dev[dev["would_be"] == "B"], "tier 1 dev, all": dev, "tier 2": t2,
            "CASMI 2022 new": new, "CASMI 2022 new, would-be 3": new[new["would_be"].astype(str) == "3"],
            "CASMI 2022 new, would-be A": new[new["would_be"].astype(str) == "A"], "CASMI 2022 new, would-be B": new[new["would_be"].astype(str) == "B"],
            "CASMI 2022 new, eMolecules": new[new["collection"] == "Emolcules"], "CASMI 2022 new, AnalytiCon": new[new["collection"] == "Analyticon"]}
    return {k: v[["molecule_id", "molecule_key", "smiles", "exact_mass"]].reset_index(drop=True) for k, v in sets.items()}


def pool_rows(keys: set[str]) -> pd.DataFrame:
    """The pool rows whose molecule_key is one of `keys` (a filtered streaming read of build/pool/pool.parquet)."""
    import pyarrow.parquet as pq
    cols = ["molecule_key", "exact_mass", "tier", "cid", "in_coconut", "in_library", "in_taxonomy", "in_pathway", "in_pubchemlite", "in_chebi", "in_norman"]
    return pq.read_table(POOL, columns=cols, filters=[("molecule_key", "in", sorted(keys))]).to_pandas()


def window_counts(sorted_mass: np.ndarray, centres: np.ndarray, ppm: float = PPM) -> np.ndarray:
    lo = np.searchsorted(sorted_mass, centres * (1 - ppm * 1e-6), side="left")
    hi = np.searchsorted(sorted_mass, centres * (1 + ppm * 1e-6), side="right")
    return hi - lo


def summary(n: np.ndarray) -> dict:
    n = np.asarray(n, float)
    if not len(n):
        return {"n": 0}
    return {"n": int(len(n)), "median": float(np.median(n)), "p75": float(np.percentile(n, 75)), "p90": float(np.percentile(n, 90)),
            "max": int(n.max()), "mean": round(float(n.mean()), 2), "share_zero": round(float((n == 0).mean()), 4)}


def random_mrr(n: int) -> float:
    """Expected MRR@25 of the answer in a window of n candidates in random order (0 for an empty window)."""
    return float(np.sum(1.0 / np.arange(1, min(n, 25) + 1)) / n) if n > 0 else 0.0


def pool_window_sizes(centres: dict[str, np.ndarray]) -> dict:
    """Tier-A and tier-A-plus-B 5 ppm window sizes at the same masses (the pool's exact_mass column, sorted)."""
    import pyarrow.parquet as pq
    mass_all = pq.read_table(POOL, columns=["exact_mass"]).column(0).to_numpy()
    assert np.all(mass_all[1:] >= mass_all[:-1])
    out = {k: {"tier A + B": summary(window_counts(mass_all, c))} for k, c in centres.items()}
    del mass_all
    mass_a = np.sort(pq.read_table(POOL, columns=["exact_mass"], filters=[("tier", "=", "A")]).column(0).to_numpy())
    for k, c in centres.items():
        out[k]["tier A"] = summary(window_counts(mass_a, c))
    return out


def stage_count(which: str) -> dict:
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    t0 = time.time()
    s = pd.read_parquet(BUILD / f"structures_{which}.parquet")
    s["in_range"] = (s["exact_mass"] >= MASS_LO) & (s["exact_mass"] <= MASS_HI)
    # pool membership by metric key, else by the plain InChIKey first block (PubChem rows carry the block)
    rows = pool_rows(set(s["metric_key"]) | set(s["block"].dropna()))
    by_key = rows.drop_duplicates("molecule_key").set_index("molecule_key")
    hit = s["metric_key"].where(s["metric_key"].isin(by_key.index), s["block"].where(s["block"].isin(by_key.index)))
    s["pool_key"] = hit
    s["pool_tier"] = hit.map(by_key["tier"])
    linked_flags = ["in_taxonomy", "in_pathway", "in_pubchemlite", "in_chebi", "in_norman"]
    r = by_key.reindex(hit)
    s["pool_in_coconut"] = r["in_coconut"].to_numpy(dtype=object)
    s["pool_in_library"] = r["in_library"].to_numpy(dtype=object)
    s["pool_in_pubchem"] = (r["cid"].fillna(-1).to_numpy() > 0)
    s["pool_linked"] = r[linked_flags].fillna(False).astype(bool).any(axis=1).to_numpy()
    s["pool_mass_diff_ppm"] = (r["exact_mass"].to_numpy() - s["exact_mass"].to_numpy()) / s["exact_mass"].to_numpy() * 1e6

    def tier_split(m: pd.Series) -> dict:
        x = s[m]
        ta = x["pool_tier"] == "A"
        return {"structures": int(len(x)), "pool_tier_A": int(ta.sum()), "pool_tier_B": int((x["pool_tier"] == "B").sum()),
                "new (no pool row)": int(x["pool_tier"].isna().sum()),
                "tier_A_by": {"coconut": int((ta & (x["pool_in_coconut"] == True)).sum()),  # noqa: E712
                              "pubchem, biology-linked (not coconut)": int((ta & (x["pool_in_coconut"] != True) & x["pool_in_pubchem"] & x["pool_linked"]).sum()),  # noqa: E712
                              "library only (no coconut, no pubchem link)": int((ta & (x["pool_in_coconut"] != True) & ~(x["pool_in_pubchem"] & x["pool_linked"])).sum())},  # noqa: E712
                "tier_A_library_flag": int((ta & (x["pool_in_library"] == True)).sum()),  # noqa: E712
                "in_pubchem_any_tier": int(x["pool_in_pubchem"].sum()),
                "in_neither_pubchem_nor_coconut": int((~x["pool_in_pubchem"] & (x["pool_in_coconut"] != True)).sum()),  # noqa: E712
                "matched_by_block_not_metric_key": int((x["pool_key"].notna() & (x["pool_key"] != x["metric_key"])).sum()),
                "pool_row_mass_off_by_more_than_5ppm": int((x["pool_key"].notna() & (x["pool_mass_diff_ppm"].abs() > PPM)).sum())}

    out = {"set": which, "structures": tier_split(pd.Series(True, index=s.index)), "structures_in_range": tier_split(s["in_range"])}
    s.to_parquet(BUILD / f"structures_{which}_pool.parquet", index=False)

    # coverage by metric key
    mkeys = set(s["metric_key"])
    mkeys_range = set(s.loc[s["in_range"], "metric_key"])
    mkeys_new = set(s.loc[s["in_range"] & s["pool_tier"].isna(), "metric_key"])
    sets = answer_sets()
    cov = {}
    for name, a in sets.items():
        k = a["molecule_key"].astype(str)
        cov[name] = {"molecules": int(len(a)), "covered": int(k.isin(mkeys).sum()), "share": round(float(k.isin(mkeys).mean()), 4) if len(a) else None,
                     "covered_in_range": int(k.isin(mkeys_range).sum()), "covered_by_a_new_row": int(k.isin(mkeys_new).sum())}
    out["coverage"] = cov

    # the proxy's chemistry: covered and not covered, by SMARTS
    patterns = {n: Chem.MolFromSmarts(p) for n, p in SMARTS.items()}
    assert all(p is not None for p in patterns.values())
    proxy = sets["tier 1 dev, would-be 3 (the class-3 proxy)"].copy()
    proxy["covered"] = proxy["molecule_key"].isin(mkeys)
    fams, hits = [], []
    for smi in proxy["smiles"]:
        mol = Chem.MolFromSmiles(smi.split(";")[0])
        h, f = families(mol, patterns) if mol is not None else ([], "unparsed")
        hits.append(h)
        fams.append(f)
    proxy["family"] = fams
    proxy["smarts"] = [";".join(h) for h in hits]
    chem = {}
    for label, m in (("covered", proxy["covered"]), ("not covered", ~proxy["covered"])):
        chem[label] = {"molecules": int(m.sum()),
                       "family": proxy.loc[m, "family"].value_counts().to_dict(),
                       "smarts": {n: int(sum(n in h for h, mm in zip(hits, m) if mm)) for n in SMARTS}}
    # the same families over the multiplex structures in range
    fam_all = []
    for smi in s.loc[s["in_range"], "smiles"]:
        mol = Chem.MolFromSmiles(smi)
        fam_all.append(families(mol, patterns)[1] if mol is not None else "unparsed")
    chem["multiplex structures in range"] = {"structures": int(s["in_range"].sum()), "family": pd.Series(fam_all).value_counts().to_dict()}
    out["proxy_chemistry"] = chem
    # provenance of the covered proxy: its other reference spectra (tier 1's refs bucket) and whether any multiplex entry of
    # its key is unambiguous (known isomers: 0)
    refs = pd.read_parquet(BENCH_BUILD / "tier1_answers.parquet", columns=["molecule_id", "refs"]).astype({"molecule_id": str}).set_index("molecule_id")["refs"]
    proxy["refs"] = proxy["molecule_id"].astype(str).map(refs)
    e = pd.read_parquet(BUILD / f"entries_{which}.parquet", columns=["smiles", "inchi", "known_isomers"])
    strings = pd.read_parquet(BUILD / f"strings_{which}.parquet", columns=["value", "metric_key"])
    e["value"] = e["smiles"].where(e["smiles"].notna(), e["inchi"])
    min_iso = e.merge(strings, on="value").groupby("metric_key")["known_isomers"].min()
    proxy["multiplex_min_known_isomers"] = proxy["molecule_key"].map(min_iso)
    chem["covered"]["refs_bucket"] = proxy.loc[proxy["covered"], "refs"].value_counts().to_dict()
    chem["not covered"]["refs_bucket"] = proxy.loc[~proxy["covered"], "refs"].value_counts().to_dict()
    chem["covered"]["with_an_unambiguous_entry (known isomers 0)"] = int((proxy.loc[proxy["covered"], "multiplex_min_known_isomers"] == 0).sum())
    proxy[["molecule_id", "molecule_key", "exact_mass", "covered", "family", "smarts", "refs", "multiplex_min_known_isomers"]].to_csv(
        RESULTS / f"proxy_coverage_{which}.csv", index=False)

    # crowding: multiplex structures within 5 ppm of each answer's exact mass
    m_range = np.sort(s.loc[s["in_range"], "exact_mass"].to_numpy())
    m_new = np.sort(s.loc[s["in_range"] & s["pool_tier"].isna(), "exact_mass"].to_numpy())
    m_notpc = np.sort(s.loc[s["in_range"] & ~s["pool_in_pubchem"] & (s["pool_in_coconut"] != True), "exact_mass"].to_numpy())  # noqa: E712
    centres = {name: sets[name]["exact_mass"].to_numpy(float) for name in ("tier 1 dev, would-be 3 (the class-3 proxy)", "tier 1 dev, would-be A", "tier 1 dev, would-be B")}
    crowd = {}
    for name, c in centres.items():
        crowd[name] = {"multiplex structures in range": summary(window_counts(m_range, c)),
                       "multiplex structures in neither PubChem nor COCONUT (tier C as the read would hold it)": summary(window_counts(m_notpc, c)),
                       "new rows (no pool row: the extra rows tier C adds in serving)": summary(window_counts(m_new, c))}
    for name, w in pool_window_sizes(centres).items():
        crowd[name].update(w)
    covered = proxy["covered"].to_numpy()
    if covered.any():
        crowd["tier 1 dev, would-be 3, covered only"] = {"multiplex structures in range": summary(window_counts(m_range, centres["tier 1 dev, would-be 3 (the class-3 proxy)"][covered])),
                                                         "multiplex structures in neither PubChem nor COCONUT (tier C as the read would hold it)": summary(window_counts(m_notpc, centres["tier 1 dev, would-be 3 (the class-3 proxy)"][covered]))}
    out["crowding"] = crowd

    # what a covered proxy answer's window would give a random order (a floor for m): the tier-C structures at its mass
    # alone, and with tier A's rows (the tier-A count includes the answer's own library row, which tier C replaces)
    pc_ = centres["tier 1 dev, would-be 3 (the class-3 proxy)"][covered]
    import pyarrow.parquet as pq
    mass_a = np.sort(pq.read_table(POOL, columns=["exact_mass"], filters=[("tier", "=", "A")]).column(0).to_numpy())
    n_c = window_counts(m_notpc, pc_)
    n_a = window_counts(mass_a, pc_)
    out["random_order_covered_proxy"] = {"tier C alone": {"window": summary(n_c), "mrr25": round(float(np.mean([random_mrr(n) for n in n_c])), 4)},
                                         "tier A + tier C": {"window": summary(n_a + n_c - 1), "mrr25": round(float(np.mean([random_mrr(n) for n in n_a + n_c - 1])), 4)}}

    # the size of a tier-C table (the new rows in range: key, SMILES, exact mass), measured in memory, never written
    import io
    import pyarrow as pa
    new_rows = s.loc[s["in_range"] & s["pool_tier"].isna(), ["metric_key", "smiles", "exact_mass"]].sort_values("exact_mass")
    buf = io.BytesIO()
    pq.write_table(pa.Table.from_pandas(new_rows, preserve_index=False), buf, compression="zstd")
    out["tier_c_table"] = {"rows": int(len(new_rows)), "parquet_zstd_bytes": buf.tell(), "smiles_bytes": int(new_rows["smiles"].str.len().sum())}
    out["pool_readme_windows_all_tier1"] = {k: {kk: v[kk] for kk in ("median", "p90")} for k, v in json.loads(POOL_COVERAGE.read_text())["crowding"].items()}
    out["seconds"] = round(time.time() - t0)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--set", choices=sorted(SETS), default="filtered")
    ap.add_argument("--stage", default="parse,key,count")
    ap.add_argument("--processes", type=int, default=len(os.sched_getaffinity(0)))
    args = ap.parse_args()
    stages = args.stage.split(",")
    BUILD.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    rec_path = RESULTS / f"counts_{args.set}.json"
    rec = json.loads(rec_path.read_text()) if rec_path.exists() else {}
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--", "rankers/class3pool"], capture_output=True, text=True).stdout.strip()
    if "parse" in stages:
        rec["parse"] = stage_parse(args.set, args.processes)
    if "key" in stages:
        rec["key"] = stage_key(args.set, args.processes)
    if "count" in stages:
        rec["count"] = stage_count(args.set)
    rec["git_commit"] = commit + ("-dirty" if dirty else "")
    rec_path.write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec.get("count", {}), indent=1)[:6000], flush=True)


if __name__ == "__main__":
    main()
