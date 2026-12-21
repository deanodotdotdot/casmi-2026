"""The pool's alias keys of the benchmark's answers (results/benchmark/hygiene/README.md, F1): pool rows whose key is not
the answer's metric key but whose SMILES has the answer's metric key and heavy-atom composition (the scorer accepts
them). The pool keys PubChem rows by their own InChIKey first block and the base rows by the metric key, and removes a
PubChem block only when it equals a base row's key or plain block (pool/build.py), so a tautomer whose block differs from
both stays a row of its own. Class 3 hides the molecule's key from the candidates (benchmark.conditions
hidden_candidate_keys); these aliases are hidden with it.

  .venv/bin/python -I benchmark/aliases.py [--processes 4]

Per benchmark molecule of both tiers: the pool rows (tiers A and B) within WINDOW_PPM of the molecule's consensus mass
(the median neutral mass of its query spectra, predict.methods.rank's m0; WINDOW_PPM covers tier A's 10 ppm window and
the 10 ppm fill, tier B's 5 ppm window inside it) whose exact mass is within BAND_DA of the answer's; their metric keys
(benchmark.scorer.key_and_composition) through the shared key cache (build/benchmark/key_cache.parquet, read only)
and part files of this script's own (build/rankers/hygiene/alias_key_cache/). Writes
benchmark/frozen/alias_keys_t{1,2}.json ({molecule_id: [pool keys]}, the molecules with aliases),
benchmark/frozen/exclude_alias_keys.txt (every alias key of both tiers, one per line: the negatives' exclusion beside
exclude_keys.txt, ranker/negatives.py) and the record results/benchmark/hygiene/f1_aliases.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from benchmark import BUILD, FROZEN, ROOT  # noqa: E402

POOL = ROOT / "build" / "pool" / "pool.parquet"
OWN_CACHE = ROOT / "build" / "rankers" / "hygiene" / "alias_key_cache"  # part files (smiles, key, composition), this script's own
RECORD = ROOT / "results" / "benchmark" / "hygiene" / "f1_aliases.json"
WINDOW_PPM = 10.0
BAND_DA = 0.5e-3
EXCLUDE_ALIAS = FROZEN / "exclude_alias_keys.txt"
PART = 200_000  # SMILES keyed per saved part
CHUNK = 500  # molecules matched at once (bounds the memory of the join)


def alias_path(tier: int) -> Path:
    return FROZEN / f"alias_keys_t{tier}.json"


def consensus_masses(tier: int) -> pd.Series:
    """molecule_id -> the median neutral mass of its query spectra (predict.methods.rank's m0)."""
    from predict.search import neutral_mass
    q = pd.read_parquet(BUILD / f"tier{tier}_queries.parquet", columns=["molecule_id", "precursor_mz", "adduct"])
    q["m"] = [neutral_mass(p, a) for p, a in zip(q["precursor_mz"], q["adduct"])]
    return q.groupby(q["molecule_id"].astype(str))["m"].median()


def _cache_tables():
    import pyarrow.parquet as pq
    from benchmark.scorer import KEY_CACHE
    if KEY_CACHE.exists():
        yield "shared", pq.read_table(KEY_CACHE, columns=["smiles", "key", "composition"])
    if OWN_CACHE.is_dir():
        for f in sorted(OWN_CACHE.glob("part-*.parquet")):
            yield "own", pq.read_table(f, columns=["smiles", "key", "composition"])


def key_table(needed, processes: int = 4, log=print, write: bool = True):
    """(an Arrow table smiles, key, composition with one row per SMILES of `needed` (an Arrow string array of distinct
    SMILES), the counts): from the shared key cache (read only), then this script's part files, then computed on
    `processes` workers in parts of PART, each saved as a new part file unless `write` is false."""
    import pyarrow as pa
    import pyarrow.compute as pc
    from benchmark.scorer import key_and_composition
    needed = pa.array(needed, pa.large_string()) if not isinstance(needed, (pa.Array, pa.ChunkedArray)) else needed
    parts, counts = [], {"smiles": len(needed), "from_shared_cache": 0, "from_own_cache": 0}
    # Build the requested-SMILES lookup once; mark its rows as shards satisfy them, shared cache first.
    index = pd.Index(needed.to_numpy(zero_copy_only=False), dtype=object)
    have = np.zeros(len(needed), bool)
    for kind, tab in (_cache_tables() if len(needed) else ()):
        tab = tab.cast(pa.schema([("smiles", pa.large_string()), ("key", pa.large_string()), ("composition", pa.large_string())]))
        if len(tab) > len(needed):  # small requests: discard unrelated rows before materialising Python strings
            tab = tab.filter(pc.is_in(tab.column("smiles"), value_set=needed))
        rows = index.get_indexer(tab.column("smiles").to_numpy(zero_copy_only=False))
        keep = rows >= 0
        keep[keep] &= ~have[rows[keep]]
        tab = tab.filter(pa.array(keep))
        if len(tab):  # one row per SMILES within each cache (the shared one is a dict on disk, each part a distinct list)
            parts.append(tab)
            have[rows[keep]] = True
            counts["from_shared_cache" if kind == "shared" else "from_own_cache"] += len(tab)
        if have.all():
            break
    todo = pc.filter(needed, pa.array(~have)).to_pylist()
    counts["computed"] = len(todo)
    t0 = time.time()
    if todo:
        log(f"metric keys: {counts['from_shared_cache']:,} from the shared cache, {counts['from_own_cache']:,} from {OWN_CACHE.name}/, computing {len(todo):,} on {processes} processes")
        n_part = len(list(OWN_CACHE.glob("part-*.parquet"))) if OWN_CACHE.is_dir() else 0
        if processes <= 1 or len(todo) < 2000:
            res = [key_and_composition(x) for x in todo]
            batches = [(todo, res)]
        else:
            batches = []
            with get_context("spawn").Pool(processes) as pool:
                for i in range(0, len(todo), PART):
                    part = todo[i:i + PART]
                    batches.append((part, pool.map(key_and_composition, part, chunksize=500)))
                    if write:
                        _save_part(part, batches[-1][1], n_part)
                        n_part += 1
                    log(f"  {min(i + len(part), len(todo)):,} / {len(todo):,} keyed ({time.time() - t0:.0f} s)")
        for part, res in batches:
            parts.append(pa.table({"smiles": pa.array(part, pa.large_string()), "key": pa.array([r[0] for r in res], pa.large_string()),
                                   "composition": pa.array([r[1] for r in res], pa.large_string())}))
    counts["compute_s"] = round(time.time() - t0, 1)
    return (pa.concat_tables(parts) if parts else pa.table({"smiles": pa.array([], pa.large_string()), "key": pa.array([], pa.large_string()),
                                                            "composition": pa.array([], pa.large_string())})), counts


def _save_part(smiles, res, n: int) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq
    OWN_CACHE.mkdir(parents=True, exist_ok=True)
    out = OWN_CACHE / f"part-{n:05d}.parquet"
    tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp")
    pq.write_table(pa.table({"smiles": smiles, "key": [r[0] for r in res], "composition": [r[1] for r in res]}), tmp)
    os.replace(tmp, out)


def layered_keys(smiles, processes: int = 4, log=print, write: bool = True) -> tuple[dict, dict]:
    """{smiles: (metric key, composition)} through key_table (for the callers that want a dict: small sets)."""
    uniq = sorted({s for s in smiles if isinstance(s, str) and s})
    tab, counts = key_table(uniq, processes, log, write)
    return dict(zip(tab.column("smiles").to_pylist(), zip(tab.column("key").to_pylist(), tab.column("composition").to_pylist()))), counts


def alias_rows(d: pd.DataFrame, accepted: dict, own_key: dict) -> pd.DataFrame:
    """The rows of `d` (mol, molecule_key: the pool key, key and composition: its SMILES' metric key and heavy-atom
    composition) that are aliases: a pool key other than the molecule's own (`own_key[mol]`) with one of its accepted
    (metric key, composition) pairs (`accepted[mol]`)."""
    ok = [(k, c) in accepted[m] and pk != own_key[m] for m, k, c, pk in zip(d["mol"], d["key"], d["composition"], d["molecule_key"])]
    return d[np.asarray(ok, bool)]


def find_aliases(cands: pd.DataFrame, answer_key: dict, accepted: dict, kc: dict) -> pd.DataFrame:
    """alias_rows over `cands` (molecule_id, molecule_key, smiles, ...) with the SMILES keyed by `kc`."""
    d = cands.assign(mol=cands["molecule_id"], key=[kc.get(s, (None, None))[0] for s in cands["smiles"]],
                     composition=[kc.get(s, (None, None))[1] for s in cands["smiles"]])
    return alias_rows(d, accepted, answer_key)


def build(processes: int = 4, log=print) -> dict:
    """The band rows of every molecule (indices into one windowed read of the pool), their distinct SMILES keyed, then
    the aliases found chunk by chunk of molecules (the keys joined in Arrow, so memory stays bounded)."""
    import pyarrow as pa
    import pyarrow.compute as pc
    from benchmark.scorer import key_and_composition, split_guesses
    from pool.windows import WindowedPool, read_windows
    t0 = time.time()
    rec = {"window_ppm": WINDOW_PPM, "band_da": BAND_DA, "pool": str(POOL.relative_to(ROOT)), "tiers": {}}
    per_tier = {}
    for tier in (1, 2):
        a = pd.read_parquet(BUILD / f"tier{tier}_answers.parquet", columns=["molecule_id", "smiles", "molecule_key", "exact_mass"])
        a["molecule_id"] = a["molecule_id"].astype(str)
        a["m0"] = a["molecule_id"].map(consensus_masses(tier))
        per_tier[tier] = a.reset_index(drop=True)
    allans = pd.concat(per_tier.values(), ignore_index=True)
    ppm = float((BAND_DA / allans["exact_mass"]).max() * 1e6 * 1.01)
    t = read_windows(POOL, allans["exact_mass"].to_numpy(), ppm, "AB", columns=("molecule_key", "smiles", "exact_mass", "tier"))
    wp = WindowedPool(t)
    log(f"pool rows within {ppm:.2f} ppm of the answers' masses: {t.num_rows:,} ({time.time() - t0:.0f} s)")
    band = {}
    for tier, a in per_tier.items():
        lo, hi = wp.window_bounds(a["exact_mass"].to_numpy(), ppm)
        rows, mols = [], []
        for i, (mass, m0, i0, i1) in enumerate(zip(a["exact_mass"], a["m0"], lo, hi)):
            idx = np.arange(i0, i1)
            ms = wp.mass[idx]
            idx = idx[(np.abs(ms - mass) <= BAND_DA) & (ms >= m0 * (1 - WINDOW_PPM * 1e-6)) & (ms < m0 * (1 + WINDOW_PPM * 1e-6))]
            rows.append(idx)
            mols.append(np.full(len(idx), i, np.int64))
        band[tier] = (np.concatenate(rows), np.concatenate(mols))
        log(f"tier {tier}: {len(band[tier][0]):,} pool rows in the band")
    all_rows = np.unique(np.concatenate([b[0] for b in band.values()]))
    needed = pc.unique(t.column("smiles").take(pa.array(all_rows)).combine_chunks().cast(pa.large_string()))
    keys, counts = key_table(needed, processes, log)
    rec["keys"] = counts
    keys = keys.cast(pa.schema([("smiles", pa.large_string()), ("key", pa.large_string()), ("composition", pa.large_string())]))
    smiles_col = t.column("smiles").combine_chunks().cast(pa.large_string())
    union = set()
    for tier, a in per_tier.items():
        rows, mols = band[tier]
        acc = {}
        for i, smi in enumerate(a["smiles"]):
            acc[i] = {key_and_composition(x) for x in split_guesses(smi)}
            acc[i] = {p for p in acc[i] if p[0] is not None}
        mismatch = sum(1 for i, k in enumerate(a["molecule_key"]) if k not in {p[0] for p in acc[i]})
        own_key = dict(enumerate(a["molecule_key"]))
        acc_keys = pa.array(sorted({p[0] for v in acc.values() for p in v}), pa.large_string())
        keys_t = keys.filter(pc.is_in(keys.column("key"), value_set=acc_keys))  # only SMILES with an answer's key can be aliases
        found, n_rows_tier = [], len(rows)
        for c0 in range(0, len(a), CHUNK):
            sel = (mols >= c0) & (mols < c0 + CHUNK)
            r, m = rows[sel], mols[sel]
            ch = pa.table({"row": pa.array(r), "mol": pa.array(m), "smiles": smiles_col.take(pa.array(r))})
            ch = ch.join(keys_t, "smiles", join_type="inner")
            if not len(ch):
                continue
            d = ch.to_pandas()
            d["molecule_key"] = wp.keys[d["row"].to_numpy()]
            d["tier"] = wp.tier[d["row"].to_numpy()]
            found.append(alias_rows(d, acc, own_key))
        al = pd.concat(found, ignore_index=True) if found else pd.DataFrame(columns=["mol", "molecule_key", "tier"])
        al["molecule_id"] = a["molecule_id"].to_numpy()[al["mol"].to_numpy(np.int64)] if len(al) else []
        doc = {str(mid): sorted(set(g["molecule_key"])) for mid, g in al.groupby("molecule_id")}
        alias_path(tier).write_text(json.dumps(dict(sorted(doc.items())), indent=0) + "\n")
        union |= set(al["molecule_key"])
        own = pd.Series(wp.keys[rows]) == a["molecule_key"].to_numpy()[mols]
        rec["tiers"][f"t{tier}"] = {"molecules": len(a), "band_rows": int(n_rows_tier),
                                    "band_rows_per_molecule_median": float(np.median(np.bincount(mols, minlength=len(a)))),
                                    "molecules_whose_own_key_is_in_the_band": int(len(np.unique(mols[own.to_numpy()]))),
                                    "molecules_with_aliases": len(doc), "alias_keys": int(al["molecule_key"].nunique()),
                                    "alias_rows_by_pool_tier": {k: int(v) for k, v in al["tier"].value_counts().items()},
                                    "aliases_per_molecule": {int(k): int(v) for k, v in al.groupby("molecule_id").size().value_counts().sort_index().items()},
                                    "answers_whose_metric_key_is_not_their_molecule_key": int(mismatch),
                                    "file": str(alias_path(tier).relative_to(ROOT))}
        log(f"tier {tier}: {len(doc):,} molecules with aliases, {al['molecule_key'].nunique():,} alias keys {rec['tiers'][f't{tier}']['alias_rows_by_pool_tier']}")
    EXCLUDE_ALIAS.write_text("\n".join(sorted(union)) + "\n")
    rec["exclude_alias_keys"] = {"file": str(EXCLUDE_ALIAS.relative_to(ROOT)), "keys": len(union)}
    rec["seconds"] = round(time.time() - t0, 1)
    rec["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--processes", type=int, default=len(os.sched_getaffinity(0)))
    a = ap.parse_args()
    rec = build(a.processes)
    old = json.loads(RECORD.read_text()) if RECORD.exists() else {}
    RECORD.parent.mkdir(parents=True, exist_ok=True)
    RECORD.write_text(json.dumps({**old, "build": rec}, indent=1) + "\n")
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
