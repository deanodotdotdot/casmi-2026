"""The ISDB references: both LOTUS energySum MGFs of data/isdb/ (untrusted: parsed with clean.readers.iter_mgf through
rankers.isdb.build_index.iter_records, never executed) as one analogue-searchable table, keyed by the metric key.

  parse   one row per MGF record: InChIKey, SMILES, InChI, adduct, precursor m/z and the peaks as written (float64)
  keys    the metric key (benchmark.scorer.key_and_composition) of every distinct (SMILES, InChI) pair, from the SMILES,
          else from the InChI (rankers.isdb.build_index.key_of), on spawn workers
  build   the references (build/isdbref/isdb_refs.parquet, isdb_fp.npy, isdb_refs.json):
            cleaning, and only this: points sorted by m/z; non-finite and non-positive points dropped (the entropy
            similarity takes their logarithm); records with fewer than MIN_PEAKS peaks dropped (CFM-ID's failure, the
            precursor alone); records without a metric key dropped; one record per (metric key, polarity), the smallest
            InChIKey (rankers/isdb/build_index.py's rule); intensities divided by the base peak (a scale no similarity
            sees). No floor, no cap, no 20 ppm merge: CFM-ID's peaks are kept, and the search's own preprocessing (the
            cut below the precursor m/z minus LOSS_MIN, sqrt and entropy weights) applies as it does to library rows.
            Columns: row, metric_key, polarity (+1 [M+H]+, -1 [M-H]-), adduct, inchikey, ik14 (the record's own InChIKey
            first block), smiles (the record's), precursor_mz, mz, intensity; isdb_fp.npy (rows, 256) uint8 the
            analogue scorer's packed Morgan fingerprint of the record's SMILES (radius 2, 2,048 bits; zeros when RDKit
            cannot read it)
  report  counts, overlap with the library's structures and coverage of tier-1 dev answers' pool neighbourhoods
          (results/rankers/class3_isdbref/references.json)

  MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec python -I rankers/class3_isdbref/references.py parse keys build report
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rankers.class3_isdbref import BUILD, RESULTS, cpus, inp  # noqa: E402

FILES = {"pos": "data/isdb/isdb_lotus_pos_energySum.mgf", "neg": "data/isdb/isdb_lotus_neg_energySum.mgf"}
POLARITY = {"pos": 1, "neg": -1}
ADDUCT = {"pos": "[M+H]+", "neg": "[M-H]-"}
MIN_PEAKS = 2
REFS, FPS = BUILD / "isdb_refs.parquet", BUILD / "isdb_fp.npy"


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# ------------------------------------------------------------------------------------------------------------ parse

def parse(which: str) -> dict:
    from rankers.isdb.build_index import iter_records
    path = inp(FILES[which])
    t0 = time.time()
    recs = []
    for meta, peaks in iter_records(path):
        g = meta.get
        p = np.zeros((0, 2)) if peaks is None else np.asarray(peaks, np.float64)
        recs.append({"inchikey": g("INCHIKEY") or None, "smiles": g("SMILES") or None, "inchi": g("INCHI") or None,
                     "adduct": g("ADDUCT") or None, "ionmode": g("IONMODE") or None,
                     "precursor_mz": float(g("PRECURSOR_MZ")) if g("PRECURSOR_MZ") else np.nan,
                     "mz": p[:, 0].tolist(), "intensity": p[:, 1].tolist()})
    df = pd.DataFrame(recs)
    df.insert(0, "record", np.arange(len(df), dtype=np.int32))
    BUILD.mkdir(parents=True, exist_ok=True)
    df.to_parquet(BUILD / f"parsed_{which}.parquet", index=False)
    doc = {"file": FILES[which], "bytes": path.stat().st_size, "records": len(df), "adducts": sorted(set(df["adduct"].dropna())),
           "without_smiles": int(df["smiles"].isna().sum()), "seconds": round(time.time() - t0, 1)}
    log(f"parsed {which}: {doc}")
    return doc


# ------------------------------------------------------------------------------------------------------------- keys

def _key_chunk(pairs: list) -> list:
    from rankers.isdb.build_index import key_of
    return [key_of(p)[0::2] for p in pairs]  # (metric key, how)


def keys(processes: int) -> dict:
    t0 = time.time()
    pairs = set()
    for w in FILES:
        t = pd.read_parquet(BUILD / f"parsed_{w}.parquet", columns=["smiles", "inchi"])
        pairs |= set(zip(t["smiles"], t["inchi"]))
    pairs = sorted(pairs, key=lambda p: (p[0] or "", p[1] or ""))
    chunks = [pairs[i:i + 500] for i in range(0, len(pairs), 500)]
    log(f"keys: {len(pairs):,} distinct (SMILES, InChI) pairs on {processes} processes")
    with get_context("spawn").Pool(processes) as pool:
        res = [r for part in pool.imap(_key_chunk, chunks) for r in part]
    df = pd.DataFrame({"smiles": [p[0] for p in pairs], "inchi": [p[1] for p in pairs], "metric_key": [r[0] for r in res], "how": [r[1] for r in res]})
    df.to_parquet(BUILD / "entry_keys.parquet", index=False)
    doc = {"pairs": len(pairs), "how": df["how"].value_counts().to_dict(), "distinct_metric_keys": int(df["metric_key"].nunique()),
           "seconds": round(time.time() - t0, 1)}
    log(f"keys: {doc}")
    return doc


# ------------------------------------------------------------------------------------------------------------ build

def clean_peaks(mz, it) -> tuple[np.ndarray, np.ndarray, dict]:
    """The only cleaning: sort by m/z, drop non-finite and non-positive points, divide by the base peak."""
    mz, it = np.asarray(mz, np.float64), np.asarray(it, np.float64)
    o = np.argsort(mz, kind="stable")
    mz, it = mz[o], it[o]
    ok = np.isfinite(mz) & np.isfinite(it) & (it > 0) & (mz > 0)
    n_bad = int((~ok).sum())
    mz, it = mz[ok], it[ok]
    if len(it):
        it = it / it.max()
    return mz, it, {"dropped_points": n_bad, "unsorted": bool((np.diff(o) < 0).any())}


def _fp_chunk(smiles: list) -> np.ndarray:
    from predict.scorers.analogue import fingerprint
    out = np.zeros((len(smiles), 256), np.uint8)
    for i, s in enumerate(smiles):
        f = fingerprint(s)
        if f is not None:
            out[i] = f
    return out


def build(processes: int) -> dict:
    from predict.class3.generate import inchikey14  # noqa: F401  (imported for the workers' warm start only)
    t0 = time.time()
    ek = pd.read_parquet(BUILD / "entry_keys.parquet")
    key_of = {(s, i): k for s, i, k in zip(ek["smiles"], ek["inchi"], ek["metric_key"])}
    parts, doc = [], {"per_polarity": {}}
    for w in FILES:
        t = pd.read_parquet(BUILD / f"parsed_{w}.parquet")
        t["metric_key"] = [key_of.get((s, i)) for s, i in zip(t["smiles"], t["inchi"])]
        cleaned = [clean_peaks(m, i) for m, i in zip(t["mz"], t["intensity"])]
        t["mz"] = [c[0] for c in cleaned]
        t["intensity"] = [c[1] for c in cleaned]
        t["n_peaks"] = [len(c[0]) for c in cleaned]
        bad_points = int(sum(c[2]["dropped_points"] for c in cleaned))
        unsorted = int(sum(c[2]["unsorted"] for c in cleaned))
        failed = t["n_peaks"] < MIN_PEAKS
        unkeyed = t["metric_key"].isna()
        wrong_adduct = t["adduct"] != ADDUCT[w]
        ok = t[~failed & ~unkeyed & ~wrong_adduct].sort_values(["metric_key", "inchikey"], kind="stable")
        dup = ok[ok.duplicated("metric_key", keep=False)]
        kept = ok.drop_duplicates("metric_key", keep="first").copy()
        kept["polarity"] = np.int8(POLARITY[w])
        close = 0
        for m in kept["mz"]:
            if len(m) > 1:
                close += int((np.diff(m) <= m[:-1] * 20e-6).sum())
        doc["per_polarity"][w] = {"records": len(t), "points_dropped_nonfinite_or_nonpositive": bad_points, "records_unsorted": unsorted,
                                  "fewer_than_2_peaks_dropped": int(failed.sum()), "unkeyed_dropped": int((unkeyed & ~failed).sum()),
                                  "other_adduct_dropped": int((wrong_adduct & ~failed & ~unkeyed).sum()), "kept_records": len(ok),
                                  "metric_keys": len(kept), "keys_with_several_records": int(dup["metric_key"].nunique()),
                                  "peaks_kept": int(kept["n_peaks"].sum()), "peaks_per_spectrum_median": float(kept["n_peaks"].median()),
                                  "peak_pairs_within_20ppm_kept": close,
                                  "metric_key_differs_from_own_inchikey14": int((kept["metric_key"] != kept["inchikey"].str[:14]).sum())}
        parts.append(kept)
    refs = pd.concat(parts, ignore_index=True).sort_values(["polarity", "metric_key"], ascending=[False, True], kind="stable").reset_index(drop=True)
    refs["ik14"] = refs["inchikey"].str[:14]
    refs.insert(0, "row", np.arange(len(refs), dtype=np.int64))
    cols = ["row", "metric_key", "polarity", "adduct", "inchikey", "ik14", "smiles", "precursor_mz", "n_peaks", "mz", "intensity"]
    refs[cols].to_parquet(REFS, index=False)
    smiles = refs["smiles"].tolist()
    chunks = [smiles[i:i + 2000] for i in range(0, len(smiles), 2000)]
    with get_context("spawn").Pool(processes) as pool:
        fp = np.concatenate(pool.map(_fp_chunk, chunks))
    np.save(FPS, fp)
    doc["rows"] = len(refs)
    doc["metric_keys"] = int(refs["metric_key"].nunique())
    doc["keys_both_polarities"] = int((refs.groupby("metric_key")["polarity"].nunique() == 2).sum())
    doc["empty_fingerprints"] = int((fp.sum(axis=1) == 0).sum())
    doc["seconds"] = round(time.time() - t0, 1)
    log(f"build: {doc}")
    return doc


class Refs:
    """The ISDB references as an analogue-searchable library: the attributes predict.scorers.analogue.AnalogueIndex
    reads (adducts, adduct_code, precursor, off, fm, fi, molecule_key), plus each row's ik14, SMILES, polarity and packed
    fingerprint, and per metric key its SMILES (the record with the smallest InChIKey over both polarities)."""

    def __init__(self, path=REFS, fp_path=FPS):
        t = pd.read_parquet(path)
        self.table = t.drop(columns=["mz", "intensity"])
        self.n = len(t)
        self.adducts = ["[M+H]+", "[M-H]-"]
        self.adduct_code = np.where(t["polarity"].to_numpy() > 0, 0, 1).astype(np.int64)
        self.precursor = t["precursor_mz"].to_numpy(np.float64)
        lens = t["mz"].map(len).to_numpy()
        self.off = np.zeros(self.n + 1, np.int64)
        np.cumsum(lens, out=self.off[1:])
        self.fm = np.concatenate([np.asarray(m, np.float64) for m in t["mz"]]) if self.n else np.zeros(0)
        self.fi = np.concatenate([np.asarray(i, np.float64) for i in t["intensity"]]) if self.n else np.zeros(0)
        self.molecule_key = t["metric_key"].to_numpy(object)
        self.key_code = pd.factorize(pd.Series(self.molecule_key, dtype=object))[0].astype(np.int64)
        self.ik14 = t["ik14"].to_numpy(object)
        self.polarity = t["polarity"].to_numpy()
        self.smiles = t["smiles"].to_numpy(object)
        self.fp = np.load(fp_path) if fp_path is not None and Path(fp_path).exists() else np.zeros((self.n, 256), np.uint8)
        o = t.sort_values(["metric_key", "inchikey"], kind="stable")
        first = o.drop_duplicates("metric_key", keep="first")
        self.key_smiles = dict(zip(first["metric_key"], first["smiles"]))
        self.key_row = dict(zip(first["metric_key"], first["row"]))  # the key's representative row (its SMILES and fingerprint)


# ----------------------------------------------------------------------------------------------------------- report

def report() -> dict:
    """Counts, overlap with the library's structures, coverage of the tier-1 dev answers and of their pool
    neighbourhoods (the answer's visible relatives in the oracle's sense: same-key, Tanimoto >= 0.7 and >= 0.3)."""
    from benchmark.class3_radius.core import fp64, popcount64
    from benchmark.class3_radius.structures import answers_t1
    from benchmark.conditions import hidden_candidate_keys
    from rankers.class3_isdbref.hiding import hidden_keys
    t0 = time.time()
    refs = Refs()
    doc = {"build": json.loads((BUILD / "build.json").read_text()) if (BUILD / "build.json").exists() else None}
    keys = set(refs.key_smiles)
    lib = pd.read_parquet(inp("build/rankers/analogue/kaggle_dataset/analogue_structures.parquet"), columns=["molecule_key"])
    libk = set(lib["molecule_key"])
    pool_a = set(pd.read_parquet(inp("build/ranker/pool_A.parquet"), columns=["molecule_key"])["molecule_key"])
    doc["structures"] = {"isdb_keys": len(keys), "in_library_structures": len(keys & libk), "not_in_library": len(keys - libk),
                         "on_a_tier_A_pool_row": len(keys & pool_a), "library_molecules": len(libk)}
    # tier-1 dev answers
    ans = answers_t1()
    from rankers.realistic import group_masks
    g = group_masks(ans["molecule_id"].to_numpy())
    h1 = hidden_keys(1)
    hidden_rows = np.fromiter((k in h1 or i in h1 for k, i in zip(refs.molecule_key, refs.ik14)), bool, refs.n)
    own = ans["molecule_key"].isin(keys).to_numpy()
    B = fp64(refs.fp)
    popB = popcount64(B)
    vis = ~hidden_rows
    near = {0.7: [], 0.5: [], 0.3: []}
    for f in ans["fp"]:
        if f is None:
            for t in near:
                near[t].append(False)
            continue
        q = fp64(f[None, :])[0]
        inter = np.bitwise_count(B[vis] & q[None, :]).sum(axis=1)
        T = inter / np.maximum(popB[vis] + int(np.bitwise_count(q).sum()) - inter, 1)
        mx = float(T.max()) if len(T) else 0.0
        for t in near:
            near[t].append(mx >= t)
    cov = {}
    for name, m in (("all", np.ones(len(ans), bool)), ("would-be A", g["would-be A"]), ("would-be B", g["would-be B"]), ("would-be 3", g["would-be 3"])):
        cov[name] = {"n": int(m.sum()), "answer_has_isdb_spectrum": int((own & m).sum()),
                     "visible_isdb_structure_at_T>=0.7": int((np.array(near[0.7]) & m).sum()),
                     "visible_isdb_structure_at_T>=0.5": int((np.array(near[0.5]) & m).sum()),
                     "visible_isdb_structure_at_T>=0.3": int((np.array(near[0.3]) & m).sum())}
    doc["tier1_dev"] = cov
    doc["hidden_under_tier1_class3"] = {"rows": int(hidden_rows.sum()), "keys": int(len(set(refs.molecule_key[hidden_rows]))),
                                        "hidden_key_set": len(h1), "standard_hidden_candidate_keys": len(hidden_candidate_keys(1, "class3"))}
    h2 = hidden_keys(2)
    hr2 = np.fromiter((k in h2 or i in h2 for k, i in zip(refs.molecule_key, refs.ik14)), bool, refs.n)
    doc["hidden_under_tier2_class3"] = {"rows": int(hr2.sum()), "keys": int(len(set(refs.molecule_key[hr2])))}
    doc["seconds"] = round(time.time() - t0, 1)
    return doc


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stages", nargs="+", choices=("parse", "keys", "build", "report"))
    ap.add_argument("--processes", type=int, default=cpus())
    a = ap.parse_args()
    BUILD.mkdir(parents=True, exist_ok=True)
    for s in a.stages:
        if s == "parse":
            doc = {w: parse(w) for w in FILES}
        elif s == "keys":
            doc = keys(a.processes)
        elif s == "build":
            doc = build(a.processes)
        else:
            doc = report()
            RESULTS.mkdir(parents=True, exist_ok=True)
            (RESULTS / "references.json").write_text(json.dumps(doc, indent=1, default=str) + "\n")
        (BUILD / f"{s}.json").write_text(json.dumps(doc, indent=1, default=str) + "\n")


if __name__ == "__main__":
    main()
