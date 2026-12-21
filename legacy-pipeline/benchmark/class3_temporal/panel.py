"""The frozen as-of-T panel (experiment 1, steps 2 and 3; the rule in results/evaluation/class3-temporal/exp1/README.md,
"Pre-registered rule", and exp1/rule.json).

Stages (each cached under build/class3_temporal/):
  candidates     library metric keys (the pool's in_library rows) not in COCONUT, exact mass 157 to 1,159 Da, with at
                 least one cleaned spectrum of a test adduct, whose pool CID is above CUT_LOW (the last CID created before
                 2023-07-01, the lowest cutoff reported)
  connectivity   per candidate, PubChem's CIDs of the same connectivity as its pool CID (PUG REST cids_type=
                 same_connectivity, PubChem's precomputed relation; stereo and isotopes ignored), one request every
                 PAUSE_S or slower; the deposition CID is the smaller of the pool's CID and their minimum. (The rule as
                 first committed named the fastidentity structure search; it stalled on timeouts after 100 molecules, and
                 the relation replaced it before the build: README.md, "Amendment".) The pool's CID
                 is the block's most-cited CID (pool/build.py: pmid_count descending, then CID ascending), which for a
                 documented block need not be the first deposited
  aliases        per candidate, the pool rows (tiers A and B) within BAND_DA of its exact mass whose RDKit ElementGraph
                 hash equals its own (a tautomer-insensitive prefilter) and whose metric key and heavy-atom composition
                 (benchmark.scorer.key_and_composition) are its own, under another key: benchmark/aliases.py's rule
  multiplex      the metric keys and InChIKey first blocks of the GNPS multiplex-library structures (data/gnps_multiplex,
                 parsed with clean.readers) at the candidates' masses
  build          the panel at cutoff T: deposition CID > T, no alias row created at or before T (0 < cid <= T) or in
                 COCONUT, not in tier 1's final slice (by membership only, rankers.realistic.final_mask); strata,
                 exposure flags, query spectra, generic Murcko scaffold, the seeded 70/30 scaffold-blocked split;
                 written as exp1/panel.json with exp1/panel_manifest.json (sha256)

  .venv/bin/python -I benchmark/class3_temporal/panel.py --stage all
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from multiprocessing import get_context
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from benchmark.class3_temporal import BENCH, BUILD, EXP1, LIBRARY, MASS_HI, MASS_LO, MULTIPLEX, POOL, ROOT  # noqa: E402

CUTOFFS = json.loads((EXP1 / "cid_dates.json").read_text())["cutoffs"] if (EXP1 / "cid_dates.json").exists() else {}
CUT_LOW = CUTOFFS["2023-07-01"]["last_cid_before"] if CUTOFFS else 168_353_645
T_DEFAULT_DATE = "2024-01-01"
FALLBACK_DATES = ["2023-07-01"]  # the rule fixed in advance: T moves earlier when the eligible panel is under MIN_PANEL
MIN_PANEL = 300
MAX_QUERY = 16
SEED = 0
DEV_SHARE = 0.7
BAND_DA = 0.5e-3
PAUSE_S = 0.35
AGENT = "mass-spec-research-client/1.0 (same-connectivity lookup)"
FASTID = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/fastidentity/smiles/cids/JSON?identity_type=same_connectivity"
RELATED = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cid}/cids/JSON?cids_type=same_connectivity"
TEST_ADDUCTS = ("[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Na]+", "[M+K]+", "[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+Cl]-")


def cutoff_cid(date: str) -> int:
    """T for a date: the last CID found created before it (cid_dates.json; CIDs above it count as post-T)."""
    return int(CUTOFFS[date]["last_cid_before"])


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------------------------------------------- the inputs

def library_pool_rows() -> pd.DataFrame:
    """The pool's in_library rows (one per library metric key): molecule_key, smiles, exact_mass, cid, pmid_count,
    in_coconut, tier."""
    path = BUILD / "library_pool_rows.parquet"
    if not path.exists():
        import pyarrow.dataset as ds
        t = ds.dataset(POOL).to_table(columns=["molecule_key", "smiles", "exact_mass", "tier", "cid", "pmid_count", "in_coconut", "in_library"],
                                      filter=ds.field("in_library"))
        BUILD.mkdir(parents=True, exist_ok=True)
        t.drop(["in_library"]).to_pandas().to_parquet(path, index=False)
    return pd.read_parquet(path)


def library_rows() -> pd.DataFrame:
    """The cleaned table's per-spectrum metadata (no peaks)."""
    import pyarrow.parquet as pq
    cols = ["molecule_key", "observation_key", "ingest_lib", "instrument_class", "adduct", "licence", "num_peaks"]
    return pq.read_table(LIBRARY, columns=cols).to_pandas()


# ------------------------------------------------------------------------------------------------------ candidates

def stage_candidates() -> pd.DataFrame:
    lp = library_pool_rows()
    rows = library_rows()
    test = rows[rows["adduct"].isin(TEST_ADDUCTS)]
    has_test = set(test["molecule_key"])
    c = lp[(~lp["in_coconut"]) & (lp["exact_mass"] >= MASS_LO) & (lp["exact_mass"] <= MASS_HI) & lp["molecule_key"].isin(has_test) & (lp["cid"] > CUT_LOW)]
    c = c.sort_values("molecule_key").reset_index(drop=True)
    c.to_parquet(BUILD / "candidates.parquet", index=False)
    log(f"candidates: {len(c):,} library keys, pool CID > {CUT_LOW:,}, not COCONUT, {MASS_LO}-{MASS_HI} Da, a test-adduct spectrum")
    return c


# ---------------------------------------------------------------------------------------------------- connectivity

def same_connectivity(smiles: str) -> list[int] | None:
    """PubChem's CIDs of the same connectivity as `smiles` (a structure search), [] when none, None when the service
    did not answer. Kept for the check against the first 100 candidates; the panel uses related_cids."""
    data = urllib.parse.urlencode({"smiles": smiles}).encode()
    for attempt in range(5):
        req = urllib.request.Request(FASTID, data=data, headers={"User-Agent": AGENT})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                doc = json.loads(r.read().decode())
            return sorted(int(x) for x in doc.get("IdentifierList", {}).get("CID", []))
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return []
            if e.code == 400:
                return None
            time.sleep(5 * (attempt + 1))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            time.sleep(5 * (attempt + 1))
    return None


def related_cids(cid: int, attempts: int = 3, timeout: float = 30.0) -> list[int] | None:
    """PubChem's precomputed same-connectivity relation of a CID (PUG REST cids_type=same_connectivity: the CIDs whose
    structure has the same connectivity, stereochemistry and isotopes ignored), None when the service did not answer."""
    for attempt in range(attempts):
        req = urllib.request.Request(RELATED.format(cid=int(cid)), headers={"User-Agent": AGENT})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                doc = json.loads(r.read().decode())
            return sorted(int(x) for x in doc.get("IdentifierList", {}).get("CID", []))
        except urllib.error.HTTPError as e:
            if e.code in (400, 404):
                return []
            time.sleep(3 * (attempt + 1))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            time.sleep(3 * (attempt + 1))
    return None


def stage_connectivity() -> dict:
    c = pd.read_parquet(BUILD / "candidates.parquet")
    path = BUILD / "connectivity.json"
    have = json.loads(path.read_text()) if path.exists() else {}
    todo = [(k, cid) for k, cid in zip(c["molecule_key"], c["cid"]) if k not in have]
    log(f"connectivity: {len(have):,} cached, {len(todo):,} to fetch (about {len(todo) * PAUSE_S / 60:.0f} min)")
    last = 0.0
    for i, (k, pool_cid) in enumerate(todo):
        wait = PAUSE_S - (time.time() - last)
        if wait > 0:
            time.sleep(wait)
        last = time.time()
        cids = related_cids(pool_cid)
        have[k] = {"min_cid": min(cids) if cids else None, "n_cids": len(cids) if cids is not None else None, "answered": cids is not None,
                   "cids_head": cids[:5] if cids else [], "pool_cid_in_relation": bool(cids) and int(pool_cid) in cids}
        if (i + 1) % 50 == 0:
            path.write_text(json.dumps(have) + "\n")
            log(f"{i + 1:,} fetched")
    path.write_text(json.dumps(have) + "\n")
    return have


# --------------------------------------------------------------------------------------------------------- aliases

_W: dict = {}


def _alias_work(job: tuple) -> tuple:
    """One candidate: (key, [(row key, cid, in_coconut, tier)] of its aliases, rows in the band, rows hash-matched)."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolHash
    from benchmark.scorer import key_and_composition
    RDLogger.DisableLog("rdApp.*")
    key, smiles, rows = job

    def eg(s):  # stereochemistry removed first: the hash keeps it, the metric key does not
        m = Chem.MolFromSmiles(s) if s else None
        if m is None:
            return None
        Chem.RemoveStereochemistry(m)
        return rdMolHash.MolHash(m, rdMolHash.HashFunction.ElementGraph)

    own = eg(smiles)
    own_key, own_comp = key_and_composition(smiles)
    out, matched = [], 0
    for rk, rs, cid, coco, tier in rows:
        if rk == key or own is None or eg(rs) != own:
            continue
        matched += 1
        k2, comp2 = key_and_composition(rs)
        if k2 is not None and k2 == own_key and comp2 == own_comp:
            out.append((rk, int(cid), bool(coco), str(tier)))
    return key, out, len(rows), matched


def band_rows(masses: np.ndarray, band: float = BAND_DA) -> pd.DataFrame:
    """The pool rows (any tier) within `band` Da of any of `masses`: molecule_key, smiles, exact_mass, cid, in_coconut,
    tier (row groups read one at a time, the pool sorted by exact mass)."""
    import pyarrow.parquet as pq
    f = pq.ParquetFile(POOL)
    m = np.sort(np.asarray(masses, np.float64))
    parts = []
    for i in range(f.num_row_groups):
        st = f.metadata.row_group(i).column(2).statistics
        if st is not None and st.has_min_max:
            lo, hi = st.min, st.max
            j = np.searchsorted(m, lo - band)
            if j >= len(m) or m[j] > hi + band:
                continue
        g = f.read_row_group(i, columns=["molecule_key", "smiles", "exact_mass", "cid", "in_coconut", "tier"]).to_pandas()
        x = g["exact_mass"].to_numpy()
        k = np.searchsorted(m, x)
        near = np.zeros(len(x), bool)
        for kk in (k - 1, k):
            ok = (kk >= 0) & (kk < len(m))
            near[ok] |= np.abs(m[kk[ok]] - x[ok]) <= band
        parts.append(g[near])
    return pd.concat(parts, ignore_index=True).sort_values("exact_mass", kind="stable").reset_index(drop=True)


def stage_aliases(processes: int) -> dict:
    c = pd.read_parquet(BUILD / "candidates.parquet")
    t0 = time.time()
    b = band_rows(c["exact_mass"].to_numpy())
    log(f"aliases: {len(b):,} pool rows within {BAND_DA} Da of the {len(c):,} candidates ({time.time() - t0:.0f} s)")
    bm = b["exact_mass"].to_numpy()
    jobs = []
    for k, s, m in zip(c["molecule_key"], c["smiles"], c["exact_mass"]):
        lo, hi = np.searchsorted(bm, [m - BAND_DA, m + BAND_DA + 1e-12])
        g = b.iloc[lo:hi]
        jobs.append((k, s, list(zip(g["molecule_key"], g["smiles"], g["cid"], g["in_coconut"], g["tier"]))))
    out, stats = {}, {"band_rows": 0, "hash_matched": 0}
    with get_context("spawn").Pool(processes) as pool:
        for k, al, n, matched in pool.imap(_alias_work, jobs, chunksize=8):
            out[k] = al
            stats["band_rows"] += n
            stats["hash_matched"] += matched
    rec = {"aliases": out, "stats": {**stats, "candidates": len(c), "with_aliases": sum(bool(v) for v in out.values()), "seconds": round(time.time() - t0, 1)}}
    (BUILD / "aliases.json").write_text(json.dumps(rec) + "\n")
    log(f"aliases: {rec['stats']}")
    return rec


# ------------------------------------------------------------------------------------------------------- multiplex

def _parse_mgf(path: str) -> list[str]:
    from clean.readers import iter_mgf, mgf_fields, read_text
    out = []
    for meta, _ in iter_mgf(read_text(Path(path))):
        f = mgf_fields(meta)
        out.append(f["smiles"] or f["inchi"] or "")
    return out


def _key_structure(s: str) -> tuple:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors
    RDLogger.DisableLog("rdApp.*")
    try:
        mol = Chem.MolFromInchi(s) if s.startswith("InChI=") else Chem.MolFromSmiles(s)
    except Exception:  # noqa: BLE001
        mol = None
    if mol is None:
        return s, None, None, None
    try:
        block = Chem.MolToInchiKey(mol)[:14] or None
    except Exception:  # noqa: BLE001
        block = None
    return s, Chem.MolToSmiles(mol), block, float(rdMolDescriptors.CalcExactMolWt(mol))


def stage_multiplex(processes: int) -> dict:
    """{"blocks": the multiplex structures' InChIKey first blocks, "keys": the metric keys of those within 1 mDa of a
    candidate's mass}."""
    from benchmark.scorer import key_and_composition
    t0 = time.time()
    files = sorted(str(p) for p in MULTIPLEX.glob("*.mgf"))
    with get_context("spawn").Pool(min(processes, len(files))) as pool:
        parts = pool.map(_parse_mgf, files)
    strings = sorted({s for p in parts for s in p if s})
    with get_context("spawn").Pool(processes) as pool:
        keyed = pool.map(_key_structure, strings, chunksize=256)
    c = pd.read_parquet(BUILD / "candidates.parquet")
    cm = np.sort(c["exact_mass"].to_numpy())
    near = []
    for s, smi, block, mass in keyed:
        if mass is None:
            continue
        j = np.searchsorted(cm, mass)
        if any(0 <= jj < len(cm) and abs(cm[jj] - mass) <= 1e-3 for jj in (j - 1, j)):
            near.append(smi)
    keys = sorted({k for k in (key_and_composition(s)[0] for s in sorted(set(near))) if k})
    rec = {"files": [Path(f).name for f in files], "entries": sum(len(p) for p in parts), "distinct_strings": len(strings),
           "parsed": sum(k[1] is not None for k in keyed), "blocks": sorted({k[2] for k in keyed if k[2]}), "keys_near_candidates": keys,
           "seconds": round(time.time() - t0, 1)}
    (BUILD / "multiplex.json").write_text(json.dumps(rec) + "\n")
    log(f"multiplex: {rec['entries']:,} entries, {rec['distinct_strings']:,} strings, {len(rec['blocks']):,} blocks, {len(keys):,} keys near candidates")
    return rec


# ----------------------------------------------------------------------------------------------------------- build

def generic_scaffold(smiles: str) -> str:
    """The generic Murcko scaffold (stereochemistry removed, atoms C, bonds single) as canonical SMILES; "" for an
    acyclic structure, None when RDKit cannot read it."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Scaffolds import MurckoScaffold
    RDLogger.DisableLog("rdApp.*")
    m = Chem.MolFromSmiles(smiles) if smiles else None
    if m is None:
        return None
    Chem.RemoveStereochemistry(m)
    try:
        core = MurckoScaffold.GetScaffoldForMol(m)
        if core.GetNumAtoms() == 0:
            return ""
        return Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(core))
    except Exception:  # noqa: BLE001
        return None


def split_groups(keys: list[str], groups: list[str], seed: int = SEED, share: float = DEV_SHARE) -> dict:
    """{key: "dev" or "confirmation"}: the groups (sorted, then one seeded permutation) fill dev until it holds `share`
    of the keys; a group never straddles the split."""
    by = {}
    for k, g in zip(keys, groups):
        by.setdefault(g, []).append(k)
    names = sorted(by)
    perm = np.random.default_rng(seed).permutation(len(names))
    out, n_dev, target = {}, 0, share * len(keys)
    for i in perm:
        side = "dev" if n_dev < target else "confirmation"
        for k in by[names[i]]:
            out[k] = side
        if side == "dev":
            n_dev += len(by[names[i]])
    return out


def pick_queries(g: pd.DataFrame, n_max: int = MAX_QUERY) -> list[str]:
    """Up to n_max observation keys of a molecule's test-adduct rows: timsTOF rows first, then the others; within each,
    round robin over the adducts in TEST_ADDUCTS order, each adduct's rows in observation-key order."""
    out = []
    for tims in (True, False):
        h = g[(g["instrument_class"] == "timsTOF") == tims]
        lists = [sorted(h.loc[h["adduct"] == a, "observation_key"]) for a in TEST_ADDUCTS]
        i = 0
        while any(i < len(x) for x in lists):
            for x in lists:
                if i < len(x):
                    out.append(x[i])
            i += 1
    return out[:n_max]


def deposition_cids(c: pd.DataFrame, conn: dict) -> np.ndarray:
    """The smaller of the pool's CID and PubChem's minimum same-connectivity CID (the pool's CID where PubChem did not
    answer or returned none)."""
    out = c["cid"].to_numpy(np.int64).copy()
    for i, k in enumerate(c["molecule_key"]):
        r = conn.get(k)
        if r and r.get("min_cid"):
            out[i] = min(out[i], int(r["min_cid"]))
    return out


def eligible(c: pd.DataFrame, T: int, conn: dict, aliases: dict, final_keys: set) -> pd.DataFrame:
    """The candidates the rule admits at cutoff T, with the reason each other candidate is out."""
    dep = deposition_cids(c, conn)
    early_alias = np.array([any((0 < a[1] <= T) or a[2] for a in aliases.get(k, [])) for k in c["molecule_key"]])
    reason = np.where(c["cid"].to_numpy() <= T, "pool CID <= T",
                      np.where(dep <= T, "earlier same-connectivity CID",
                               np.where(early_alias, "alias created by T or in COCONUT",
                                        np.where(c["molecule_key"].isin(final_keys), "final slice", ""))))
    return c.assign(deposition_cid=dep, excluded=reason)


def stage_build(date: str | None) -> dict:
    import pyarrow.parquet as pq
    from predict.scorers.poolprior import structure_features
    from rankers.realistic import final_mask
    t0 = time.time()
    c = pd.read_parquet(BUILD / "candidates.parquet")
    conn = json.loads((BUILD / "connectivity.json").read_text())
    al = json.loads((BUILD / "aliases.json").read_text())["aliases"]
    mx = json.loads((BUILD / "multiplex.json").read_text())
    t1 = pd.read_parquet(BENCH / "tier1_answers.parquet", columns=["molecule_id", "molecule_key"])
    t2 = pd.read_parquet(BENCH / "tier2_answers.parquet", columns=["molecule_id", "molecule_key"])
    final_keys = set(t1.loc[final_mask(t1["molecule_id"].astype(str).to_numpy()), "molecule_key"])  # membership only
    sizes = {}
    for d in CUTOFFS:
        T = cutoff_cid(d)
        if T < CUT_LOW:
            continue
        e = eligible(c, T, conn, al, final_keys)
        sizes[d] = {"T": T, "eligible": int((e["excluded"] == "").sum()), "excluded": e.loc[e["excluded"] != "", "excluded"].value_counts().to_dict()}
    chosen = date or T_DEFAULT_DATE
    for fb in [chosen] + FALLBACK_DATES:
        if sizes[fb]["eligible"] >= MIN_PANEL:
            chosen = fb
            break
    T = cutoff_cid(chosen)
    e = eligible(c, T, conn, al, final_keys)
    p = e[e["excluded"] == ""].copy().reset_index(drop=True)
    rows = library_rows()
    rows = rows[rows["molecule_key"].isin(set(p["molecule_key"]))]
    by_key = dict(tuple(rows.groupby("molecule_key")))
    ex_keys = set((ROOT / "benchmark" / "frozen" / "exclude_keys.txt").read_text().split())
    ex_alias = set((ROOT / "benchmark" / "frozen" / "exclude_alias_keys.txt").read_text().split())
    t1k, t2k = set(t1["molecule_key"]), set(t2["molecule_key"])
    blocks, mkeys = set(mx["blocks"]), set(mx["keys_near_candidates"])
    mols = []
    for r in p.itertuples(index=False):
        g = by_key[r.molecule_key]
        gt = g[g["adduct"].isin(TEST_ADDUCTS)]
        q = pick_queries(gt)
        qrows = gt.set_index("observation_key").loc[q]
        sf = structure_features(r.smiles)
        from rdkit import Chem
        m = Chem.MolFromSmiles(r.smiles)
        ik14 = Chem.MolToInchiKey(m)[:14] if m is not None else None
        libs = qrows["ingest_lib"].value_counts()
        mols.append({
            "molecule_key": r.molecule_key, "smiles": r.smiles, "exact_mass": round(float(r.exact_mass), 6), "inchikey14": ik14,
            "pool_cid": int(r.cid), "deposition_cid": int(r.deposition_cid), "pmid_count": int(r.pmid_count),
            "connectivity_min_cid": (conn.get(r.molecule_key) or {}).get("min_cid"),
            "aliases": [a[0] for a in al.get(r.molecule_key, [])],
            "np_score": None if not np.isfinite(sf[0]) else round(float(sf[0]), 4),
            "np_like": bool(np.isfinite(sf[0]) and sf[0] > 0),
            "timstof": bool((qrows["instrument_class"] == "timsTOF").any()),
            "documented": bool(r.pmid_count > 0),
            "source": str(libs.index[0]), "sources": sorted(set(g["ingest_lib"])),
            "multiplex": bool(r.molecule_key in mkeys or r.molecule_key in blocks or (ik14 is not None and ik14 in blocks)),
            "enveda180": bool((g["ingest_lib"] == "enveda-180").any()),
            "tier1": r.molecule_key in t1k, "tier2": r.molecule_key in t2k,
            "exposure": {"in_exclude_keys": r.molecule_key in ex_keys, "in_exclude_alias_keys": r.molecule_key in ex_alias,
                         "ranker_training_positive_possible": r.molecule_key not in ex_keys,
                         "in_competition_train": bool((g["licence"] == "competition").any()), "massspecgym": None},
            "scaffold": generic_scaffold(r.smiles),
            "query_observation_keys": q, "query_adducts": qrows["adduct"].tolist(), "query_instruments": qrows["instrument_class"].tolist(),
            "n_spectra_total": int(len(g)), "n_test_adduct_spectra": int(len(gt)),
        })
    for x in mols:
        x["headline"] = bool(x["np_like"] and not x["multiplex"] and not x["enveda180"])
    groups = [x["scaffold"] if x["scaffold"] else f"acyclic:{x['molecule_key']}" for x in mols]
    side = split_groups([x["molecule_key"] for x in mols], groups)
    for x, g in zip(mols, groups):
        x["split"], x["split_group"] = side[x["molecule_key"]], g
    # the siblings: library molecules whose deposition CID is above T (the pool's CID unless a lookup corrected it)
    lp = library_pool_rows()
    dep = lp.set_index("molecule_key")["cid"].copy()
    corr = e.set_index("molecule_key")["deposition_cid"]
    dep.loc[corr.index] = corr
    panel_keys = {x["molecule_key"] for x in mols}
    siblings = sorted(set(dep.index[dep.to_numpy() > T]) - panel_keys)
    corrected_pre_t = sorted(k for k in corr.index if lp.set_index("molecule_key").at[k, "cid"] > T >= corr[k])
    doc = {"panel": "c3-temporal", "rule": "results/evaluation/class3-temporal/exp1/README.md#pre-registered-rule (exp1/rule.json)",
           "date": chosen, "T": T, "T_first_cid_on_or_after": int(CUTOFFS[chosen]["first_cid"]), "seed": SEED, "dev_share": DEV_SHARE,
           "n": len(mols), "n_dev": sum(x["split"] == "dev" for x in mols), "n_confirmation": sum(x["split"] == "confirmation" for x in mols),
           "siblings_hidden": siblings, "pre_t_by_connectivity_kept_visible": corrected_pre_t,
           "sizes_by_cutoff": sizes, "molecules": mols}
    text = json.dumps(doc, indent=1, sort_keys=False) + "\n"
    (EXP1 / "panel.json").write_text(text)
    sha = hashlib.sha256(text.encode()).hexdigest()
    man = {"file": "results/evaluation/class3-temporal/exp1/panel.json", "sha256": sha, "n": len(mols), "n_dev": doc["n_dev"],
           "n_confirmation": doc["n_confirmation"], "T": T, "date": chosen, "siblings_hidden": len(siblings),
           "inputs": {"pool": str(POOL), "pool_size": POOL.stat().st_size, "library": str(LIBRARY), "library_size": LIBRARY.stat().st_size},
           "seconds": round(time.time() - t0, 1)}
    (EXP1 / "panel_manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    log(f"panel at {chosen} (T {T:,}): {len(mols):,} molecules, dev {doc['n_dev']:,}, siblings hidden {len(siblings):,}; sha256 {sha[:16]}")
    return man


def load_panel(check: bool = True) -> dict:
    """The frozen panel, its sha256 checked against the manifest."""
    text = (EXP1 / "panel.json").read_text()
    if check:
        want = json.loads((EXP1 / "panel_manifest.json").read_text())["sha256"]
        if hashlib.sha256(text.encode()).hexdigest() != want:
            raise SystemExit("panel.json does not match its manifest's sha256")
    return json.loads(text)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stage", choices=["candidates", "connectivity", "aliases", "multiplex", "build", "all"], default="all")
    ap.add_argument("--processes", type=int, default=len(os.sched_getaffinity(0)))
    ap.add_argument("--date", default=None)
    a = ap.parse_args()
    BUILD.mkdir(parents=True, exist_ok=True)
    if a.stage in ("candidates", "all"):
        stage_candidates()
    if a.stage in ("connectivity", "all"):
        stage_connectivity()
    if a.stage in ("aliases", "all"):
        stage_aliases(a.processes)
    if a.stage in ("multiplex", "all"):
        stage_multiplex(a.processes)
    if a.stage in ("build", "all"):
        stage_build(a.date)


if __name__ == "__main__":
    main()
