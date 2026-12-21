"""ISDB's compact index for the isdb scorer (predict/scorers/isdb.py; results/rankers/isdb/README.md): the LOTUS
energy-summed CFM-ID 4 spectra of data/isdb/ (scripts/download_raw.py --only isdb) parsed with clean/readers.py's MGF
parser, keyed by the competition scorer's metric key (benchmark.scorer.key_and_composition: stereochemistry removed,
RDKit's canonical tautomer, InChIKey first block) from the entry's SMILES, or its InChI when RDKit cannot key the SMILES;
the failed one-peak predictions dropped; and the pool's tier-A rows mapped onto it by the metric key of their SMILES.

  .venv/bin/python -I rankers/isdb/build_index.py parse      # build/rankers/isdb/parsed_{pos,neg}.parquet (one row per MGF record)
  .venv/bin/python -I rankers/isdb/build_index.py keys       # build/rankers/isdb/entry_keys.parquet (the entries' metric keys)
  .venv/bin/python -I rankers/isdb/build_index.py tiera      # build/rankers/isdb/tierA_metric_keys.parquet (every tier-A row's)
  .venv/bin/python -I rankers/isdb/build_index.py dataset    # build/rankers/isdb/kaggle_dataset/ and the manifest

The shipped dataset (mass-spec-isdb; build/rankers/isdb/kaggle_dataset/):
  isdb_spectra.parquet  one row per (metric key, polarity) that a tier-A row maps to: metric_key, polarity (+1 for the
                        [M+H]+ prediction, -1 for [M-H]-), the source entry's InChIKey and precursor m/z, and the peaks
                        (mz, intensity: float32 lists, m/z ascending; CFM-ID writes float32 values, so nothing is rounded);
  isdb_tierA.parquet    candidate_key (the pool's molecule_key of a tier-A row) -> metric_key, for every tier-A row whose
                        metric key has an ISDB spectrum of either polarity;
  isdb_manifest.json    counts, sizes and md5s (copied to results/rankers/isdb/index.json); README.md (the attribution
                        CC BY 4.0 asks for) and dataset-metadata.json.
Several entries of one polarity can share a metric key (tautomers, stereoisomers, salts); the one with the smallest
InChIKey is kept, and the manifest counts the groups and how many of them carry different peaks.

The tier-A rows' metric keys come from the benchmark's metric-key cache (build/benchmark/key_cache.parquet, the same
function benchmark.scorer.key_and_composition on the same SMILES, read only) where it holds the SMILES, and are computed
for the rest; a seeded sample of the cached values is recomputed and must agree. Workers use the spawn start method
(the `__main__` guard below; AGENTS.md, "Memory on the laptop"). Nothing here executes anything from data/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from rankers.common import BUILD, POOL, RESULTS, ROOT, dump, git_commit, log  # noqa: E402

DATA = ROOT / "data" / "isdb"
FILES = {"pos": DATA / "isdb_lotus_pos_energySum.mgf", "neg": DATA / "isdb_lotus_neg_energySum.mgf"}
PROVIDER_MD5 = {"pos": "c025e3365ca913b46ec4f6637d381911", "neg": "030bafb2b7b17b4ce49aa4d6ed9d2ef3"}  # Zenodo 14887271's file list
POLARITY = {"pos": 1, "neg": -1}
ADDUCT = {"pos": "[M+H]+", "neg": "[M-H]-"}
OUT = BUILD / "isdb"
DATASET = OUT / "kaggle_dataset"
KEY_CACHE = ROOT / "build" / "benchmark" / "key_cache.parquet"
SPECTRA, TIER_A, MANIFEST = "isdb_spectra.parquet", "isdb_tierA.parquet", "isdb_manifest.json"
MIN_PEAKS = 2  # a one-peak prediction is CFM-ID's failure mode (the precursor alone): dropped
PROCESSES = 6
CHUNK_BYTES = 1 << 25


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------------------ parse

def iter_records(path: Path, chunk_bytes: int = CHUNK_BYTES):
    """(meta, peaks) of every record of an MGF, through clean.readers.iter_mgf on chunks cut after an END IONS line, so
    that the 0.9 GB file is never held as one string."""
    from clean.readers import iter_mgf
    rest = b""
    with open(path, "rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            buf = rest + buf
            cut = buf.rfind(b"END IONS")
            end = buf.find(b"\n", cut) if cut >= 0 else -1
            if end < 0:
                rest = buf
                continue
            text, rest = buf[:end + 1], buf[end + 1:]
            yield from iter_mgf(text.decode("utf-8", "replace"))
    if rest.strip():
        yield from iter_mgf(rest.decode("utf-8", "replace"))


def parse(which: str) -> dict:
    """One row per record of the file: its fields and its peaks (float32, m/z ascending)."""
    path = FILES[which]
    t0 = time.time()
    cols = {k: [] for k in ("inchikey", "smiles", "inchi", "formula", "adduct", "ionmode", "precursor_mz", "num_peaks")}
    mz, it, lens = [], [], []
    roundtrip = 0.0
    for meta, peaks in iter_records(path):
        g = meta.get
        cols["inchikey"].append(g("INCHIKEY") or None)
        cols["smiles"].append(g("SMILES") or None)
        cols["inchi"].append(g("INCHI") or None)
        cols["formula"].append(g("MOLECULAR_FORMULA") or None)
        cols["adduct"].append(g("ADDUCT") or None)
        cols["ionmode"].append(g("IONMODE") or None)
        cols["precursor_mz"].append(float(g("PRECURSOR_MZ")) if g("PRECURSOR_MZ") else np.nan)
        cols["num_peaks"].append(int(g("NUM_PEAKS")) if g("NUM_PEAKS") else -1)
        if peaks is None:
            peaks = np.zeros((0, 2))
        o = np.argsort(peaks[:, 0], kind="stable")
        p32 = peaks[o].astype(np.float32)
        if len(p32):
            roundtrip = max(roundtrip, float(np.abs(p32[:, 0].astype(np.float64) - peaks[o, 0]).max()))
        mz.append(p32[:, 0])
        it.append(p32[:, 1])
        lens.append(len(p32))
    n = len(lens)
    offsets = np.zeros(n + 1, np.int32)
    np.cumsum(lens, out=offsets[1:])
    flat_mz = np.concatenate(mz) if mz else np.zeros(0, np.float32)
    flat_it = np.concatenate(it) if it else np.zeros(0, np.float32)
    table = pa.table({"record": pa.array(np.arange(n, dtype=np.int32)), **{k: pa.array(v) for k, v in cols.items()},
                      "n_peaks": pa.array(np.asarray(lens, np.int32)),
                      "mz": pa.ListArray.from_arrays(pa.array(offsets), pa.array(flat_mz)),
                      "intensity": pa.ListArray.from_arrays(pa.array(offsets), pa.array(flat_it))})
    out = OUT / f"parsed_{which}.parquet"
    OUT.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, out, compression="zstd")
    lens = np.asarray(lens)
    doc = {"file": str(path.relative_to(ROOT)), "bytes": path.stat().st_size, "records": n, "peaks": int(lens.sum()),
           "num_peaks_field_agrees": int(np.sum(np.asarray(cols["num_peaks"]) == lens)),
           "peaks_per_record": {"median": float(np.median(lens)), "p90": float(np.percentile(lens, 90)), "max": int(lens.max())},
           "one_peak_or_fewer": int((lens < MIN_PEAKS).sum()), "adducts": sorted(set(cols["adduct"]) - {None}),
           "ionmodes": sorted(set(cols["ionmode"]) - {None}), "max_mz_float32_roundtrip": roundtrip,
           "without_smiles": int(sum(s is None for s in cols["smiles"])), "seconds": round(time.time() - t0, 1)}
    log(f"parsed {which}: {json.dumps(doc)}")
    return doc


# ------------------------------------------------------------------------------------------------------------- keys

def key_of(pair: tuple) -> tuple:
    """(metric key, composition, how) of an entry from its SMILES, else from its InChI (via RDKit's SMILES of it)."""
    from rdkit import Chem, RDLogger
    from benchmark.scorer import key_and_composition
    RDLogger.DisableLog("rdApp.*")
    smiles, inchi = pair
    if smiles:
        k, c = key_and_composition(smiles)
        if k is not None:
            return k, c, "smiles"
    if inchi:
        mol = Chem.MolFromInchi(inchi)
        if mol is not None:
            k, c = key_and_composition(Chem.MolToSmiles(mol))
            if k is not None:
                return k, c, "inchi"
    return None, None, "none"


def _key_smiles(s: str) -> str | None:
    from benchmark.scorer import key_and_composition
    return key_and_composition(s)[0]


def pool_map(fn, items: list, processes: int = PROCESSES, chunksize: int = 200) -> list:
    if not items:
        return []
    if processes <= 1:
        return [fn(x) for x in items]
    with get_context("spawn").Pool(processes) as p:
        return p.map(fn, items, chunksize=chunksize)


def keys(processes: int = PROCESSES) -> dict:
    t0 = time.time()
    pairs = set()
    for which in FILES:
        t = pq.read_table(OUT / f"parsed_{which}.parquet", columns=["smiles", "inchi"])
        pairs |= set(zip(t.column("smiles").to_pylist(), t.column("inchi").to_pylist()))
    pairs = sorted(pairs, key=lambda p: (p[0] or "", p[1] or ""))
    log(f"keys: {len(pairs):,} distinct (SMILES, InChI) pairs on {processes} processes")
    res = pool_map(key_of, pairs, processes)
    df = pa.table({"smiles": [p[0] for p in pairs], "inchi": [p[1] for p in pairs], "metric_key": [r[0] for r in res],
                   "composition": [r[1] for r in res], "how": [r[2] for r in res]})
    pq.write_table(df, OUT / "entry_keys.parquet", compression="zstd")
    how = {h: int(sum(r[2] == h for r in res)) for h in ("smiles", "inchi", "none")}
    doc = {"pairs": len(pairs), "how": how, "distinct_metric_keys": len({r[0] for r in res if r[0]}), "seconds": round(time.time() - t0, 1)}
    log(f"keys: {doc}")
    return doc


def tier_a_rows() -> tuple[list, list]:
    """(molecule_key, smiles) of every tier-A pool row, streamed by row group (the pool is 93 M rows)."""
    keys_, smiles = [], []
    f = pq.ParquetFile(POOL)
    for b in f.iter_batches(batch_size=1 << 20, columns=["molecule_key", "smiles", "tier"]):
        m = np.asarray(b.column(2).to_numpy(zero_copy_only=False)) == "A"
        if m.any():
            idx = np.flatnonzero(m)
            keys_ += b.column(0).take(pa.array(idx)).to_pylist()
            smiles += b.column(1).take(pa.array(idx)).to_pylist()
    return keys_, smiles


def tiera(processes: int = PROCESSES, check: int = 2000) -> dict:
    t0 = time.time()
    keys_, smiles = tier_a_rows()
    log(f"tiera: {len(keys_):,} tier-A rows ({time.time() - t0:.0f} s)")
    want = set(smiles)
    kc = pq.read_table(KEY_CACHE, columns=["smiles", "key"])
    cached = {s: k for s, k in zip(kc.column("smiles").to_pylist(), kc.column("key").to_pylist()) if s in want}
    del kc
    todo = sorted(want - set(cached))
    log(f"tiera: {len(cached):,} SMILES in {KEY_CACHE.relative_to(ROOT)}, {len(todo):,} to compute on {processes} processes")
    rng = np.random.default_rng(0)
    sample = sorted(rng.choice(sorted(cached), size=min(check, len(cached)), replace=False).tolist()) if cached else []
    t1 = time.time()
    res = pool_map(_key_smiles, todo + sample, processes)
    computed = dict(zip(todo, res[:len(todo)]))
    disagree = [s for s, k in zip(sample, res[len(todo):]) if k != cached[s]]
    if disagree:
        raise SystemExit(f"{len(disagree)} of {len(sample)} cached metric keys disagree with a recomputation, e.g. {disagree[:3]}")
    allk = {**cached, **computed}
    mk = [allk[s] for s in smiles]
    pq.write_table(pa.table({"candidate_key": keys_, "smiles": smiles, "metric_key": mk,
                             "source": ["cache" if s in cached else "computed" for s in smiles]}), OUT / "tierA_metric_keys.parquet", compression="zstd")
    doc = {"tier_a_rows": len(keys_), "distinct_smiles": len(want), "from_cache": len(cached), "computed": len(todo),
           "cache_check": {"sample": len(sample), "disagree": 0, "seed": 0}, "without_metric_key": int(sum(k is None for k in mk)),
           "metric_key_equals_pool_key": int(sum(a == b for a, b in zip(keys_, mk))), "compute_seconds": round(time.time() - t1, 1),
           "seconds": round(time.time() - t0, 1)}
    log(f"tiera: {doc}")
    return doc


# ---------------------------------------------------------------------------------------------------------- dataset

DATASET_README = """# mass-spec-isdb

ISDB, the In Silico Spectral Database of natural products (version 5.0.0, Zenodo record 14887271,
https://doi.org/10.5281/zenodo.14887271; P.-M. Allard, J. Bisson, A. Rutz), licensed CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/): CFM-ID 4.4.7 predictions for the LOTUS natural products, the
energy-summed [M+H]+ and [M-H]- spectra of isdb_lotus_pos_energySum.mgf and isdb_lotus_neg_energySum.mgf.

Changes made: the MGFs were parsed, the one-peak predictions dropped, every entry keyed by the competition scorer's
metric key (stereochemistry removed, RDKit's canonical tautomer, InChIKey first block), one entry kept per key and
polarity, and only the keys of the candidate pool's tier-A rows kept; isdb_tierA.parquet maps the pool's keys onto
them. Built by rankers/isdb/build_index.py of the mass-spec repository; isdb_manifest.json has the counts and md5s.
"""


def dataset() -> dict:
    t0 = time.time()
    ek = pq.read_table(OUT / "entry_keys.parquet").to_pandas()
    key_of_pair = {(s, i): k for s, i, k in zip(ek["smiles"], ek["inchi"], ek["metric_key"])}
    parts, doc = [], {"source": {}, "per_polarity": {}}
    for which in FILES:
        t = pq.read_table(OUT / f"parsed_{which}.parquet").to_pandas()
        t["metric_key"] = [key_of_pair[(s, i)] for s, i in zip(t["smiles"], t["inchi"])]
        t["polarity"] = np.int8(POLARITY[which])
        bad_adduct = int((t["adduct"] != ADDUCT[which]).sum())
        failed = t["n_peaks"] < MIN_PEAKS
        unkeyed = t["metric_key"].isna()
        ok = t[~failed & ~unkeyed].sort_values(["metric_key", "inchikey"], kind="stable")
        dup = ok[ok.duplicated("metric_key", keep=False)]
        differing = 0
        for _, g in dup.groupby("metric_key", sort=False):
            first = g.iloc[0]
            differing += int(any(len(r.mz) != len(first.mz) or not (np.array_equal(r.mz, first.mz) and np.array_equal(r.intensity, first.intensity))
                                 for r in g.iloc[1:].itertuples()))
        kept = ok.drop_duplicates("metric_key", keep="first")
        differs = int((t["metric_key"].notna() & (t["metric_key"] != t["inchikey"].str[:14])).sum())
        doc["per_polarity"][which] = {"records": len(t), "adduct_not_" + ADDUCT[which]: bad_adduct, "one_peak_dropped": int(failed.sum()),
                                      "metric_key_differs_from_inchikey14": differs,
                                      "unkeyed_dropped": int((unkeyed & ~failed).sum()), "kept_records": len(ok),
                                      "distinct_metric_keys": len(kept), "keys_with_several_records": int(dup["metric_key"].nunique()),
                                      "of_which_peaks_differ": differing}
        doc["source"][which] = {"file": str(FILES[which].relative_to(ROOT)), "bytes": FILES[which].stat().st_size, "provider_md5": PROVIDER_MD5[which]}
        parts.append(kept[["metric_key", "polarity", "inchikey", "precursor_mz", "mz", "intensity"]])
    import pandas as pd
    allk = pd.concat(parts, ignore_index=True)
    isdb_keys = set(allk["metric_key"])
    pq.write_table(pa.table({"metric_key": allk["metric_key"].tolist(), "polarity": pa.array(allk["polarity"].to_numpy(np.int8)),
                             "inchikey": allk["inchikey"].tolist()}), OUT / "isdb_keys_all.parquet", compression="zstd")  # every kept entry (coverage.py)
    ta = pq.read_table(OUT / "tierA_metric_keys.parquet", columns=["candidate_key", "metric_key"]).to_pandas()
    ta = ta[ta["metric_key"].isin(isdb_keys)].sort_values("candidate_key", kind="stable").reset_index(drop=True)
    used = set(ta["metric_key"])
    ship = allk[allk["metric_key"].isin(used)].sort_values(["polarity", "metric_key"], ascending=[False, True], kind="stable").reset_index(drop=True)
    DATASET.mkdir(parents=True, exist_ok=True)
    spectra = pa.table({"metric_key": pa.array(ship["metric_key"].tolist(), pa.string()), "polarity": pa.array(ship["polarity"].to_numpy(np.int8)),
                        "inchikey": pa.array(ship["inchikey"].tolist(), pa.string()), "precursor_mz": pa.array(ship["precursor_mz"].to_numpy(np.float64)),
                        "mz": pa.array(ship["mz"].tolist(), pa.list_(pa.float32())), "intensity": pa.array(ship["intensity"].tolist(), pa.list_(pa.float32()))})
    pq.write_table(spectra, DATASET / SPECTRA, compression="zstd")
    pq.write_table(pa.table({"candidate_key": pa.array(ta["candidate_key"].tolist(), pa.string()), "metric_key": pa.array(ta["metric_key"].tolist(), pa.string())}),
                   DATASET / TIER_A, compression="zstd")
    (DATASET / "README.md").write_text(DATASET_README)
    (DATASET / "dataset-metadata.json").write_text(json.dumps({"title": "mass-spec-isdb", "id": "deanodotdotdot/mass-spec-isdb",
                                                                "licenses": [{"name": "other"}]}, indent=1) + "\n")
    pos_keys = set(allk.loc[allk["polarity"] == 1, "metric_key"])
    neg_keys = set(allk.loc[allk["polarity"] == -1, "metric_key"])
    doc["index"] = {"metric_keys_any_polarity": len(isdb_keys), "pos_keys": len(pos_keys), "neg_keys": len(neg_keys), "both": len(pos_keys & neg_keys)}
    doc["tier_a"] = {"rows_mapped": len(ta), "metric_keys_mapped": len(used), "isdb_keys_without_a_tier_a_row": len(isdb_keys - used),
                     "rows_mapped_with_pos": int(ta["metric_key"].isin(pos_keys).sum()), "rows_mapped_with_neg": int(ta["metric_key"].isin(neg_keys).sum())}
    doc["shipped"] = {"spectra_rows": len(ship), "pos_rows": int((ship["polarity"] == 1).sum()), "neg_rows": int((ship["polarity"] == -1).sum()),
                      "peaks": int(ship["mz"].map(len).sum())}
    doc["files"] = {p.name: {"bytes": p.stat().st_size, "md5": md5(p)} for p in sorted(DATASET.iterdir()) if p.name != MANIFEST}
    doc["dataset_bytes"] = sum(v["bytes"] for v in doc["files"].values())
    doc["pool"] = {"path": str(POOL.relative_to(ROOT)), "bytes": POOL.stat().st_size, "mtime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(POOL.stat().st_mtime))}
    doc["build"] = {"parsed": {w: md5(OUT / f"parsed_{w}.parquet") for w in FILES}, "entry_keys": md5(OUT / "entry_keys.parquet"),
                    "tierA_metric_keys": md5(OUT / "tierA_metric_keys.parquet")}
    for name in ("parse", "keys", "tiera"):
        p = OUT / f"stage_{name}.json"
        if p.exists():
            doc[name] = json.loads(p.read_text())
    doc["git_commit"] = git_commit()
    doc["seconds"] = round(time.time() - t0, 1)
    dump(doc, DATASET / MANIFEST)
    dump(doc, RESULTS / "isdb" / "index.json")
    log(f"dataset: {json.dumps({k: doc[k] for k in ('index', 'tier_a', 'shipped', 'dataset_bytes')})}")
    return doc


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stages", nargs="+", choices=("parse", "keys", "tiera", "dataset"))
    ap.add_argument("--processes", type=int, default=PROCESSES)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for s in a.stages:
        if s == "parse":
            doc = {w: parse(w) for w in FILES}
        elif s == "keys":
            doc = keys(a.processes)
        elif s == "tiera":
            doc = tiera(a.processes)
        else:
            dataset()
            continue
        dump({**doc, "git_commit": git_commit()} if isinstance(doc, dict) else doc, OUT / f"stage_{s}.json")


if __name__ == "__main__":
    main()
