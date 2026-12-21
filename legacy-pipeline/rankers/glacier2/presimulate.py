"""glacier2's simulations for its score tables at the submitted scope, made before the tables are scored
(results/rankers/glacier2/README.md, "The score tables"): the (SMILES, adduct label, energy) pairs the scorer needs on the
`_top300` tables at GLACIER's G (per condition and molecule, the first G keys whose composition occurs twice or more,
times each comparable spectrum's simulation label and energies under the scorer's policy and modes), less those GLACIER's
default cache holds, simulated one at a time (batch 1) on `--processes` workers of `--threads` torch threads each, and
appended to build/rankers/glacier/sim_cache/ as glacier's own part files. [M+H]+ and [M+Na]+ go through glacier's
`simulate` exactly as the glacier scorer runs it, the other labels through glacier2's simulate_as. `--recheck` cached
simulations of each kind are recomputed by the workers first and must agree exactly, or nothing is appended.

  .venv/bin/python -I rankers/glacier2/presimulate.py --tables t1_retier t1_retier_resample t2_retier_resample t2 t1 \
      --molecules build/rankers/regroup/dev_glacier_clean.txt --processes 1 --threads 4 --out build/rankers/glacier2/presimulate.json

`--tag TAG` reads the tables built with another ranker checkpoint (rerank_<table>_top<N>_<TAG>.parquet,
benchmark/rerank_features.py --tag; their keys' SMILES from build/rankers/<TAG>/, rankers.scope.key_smiles), as
rankers/score.py --tag scores them (results/rankers/stack3/README.md).
"""
from __future__ import annotations

import os
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))  # run as a script under `python -I`

import numpy as np  # noqa: E402

from rankers.common import log  # noqa: E402

_MODEL = None


def _init(threads: int) -> None:
    global _MODEL
    from predict.scorers.glacier import load
    from predict.scorers.glacier._scorer import LOCAL_CHECKPOINT
    _MODEL = load(LOCAL_CHECKPOINT, threads=threads)


def one(pair):
    """One simulation as Glacier2Scorer.simulate makes it, kept as glacier's strongest()."""
    from predict.scorers.glacier import simulate
    from predict.scorers.glacier._scorer import INSTRUMENT, strongest
    from predict.scorers.glacier2._scorer import SIM_ARGS
    from predict.scorers.glacier2._sim import simulate_as
    s, a, e = pair
    if a in ("[M+H]+", "[M+Na]+"):
        sim = simulate(_MODEL, [s], [float("nan") if e < 0 else e], a, INSTRUMENT, batch_size=1, device="cpu")[0]
    else:
        embed, mass = SIM_ARGS[a]
        sim = simulate_as(_MODEL, s, float("nan") if e < 0 else e, embed, mass, INSTRUMENT, device="cpu")
    return pair, (None if sim is None else strongest(sim.mz, sim.intensity))


def pairs_of(top: int, g: int, tables, molecules: set | None, tag: str | None = None) -> tuple[set, dict]:
    from predict.scorers.glacier2 import _scorer as S
    from rankers import scope as SC
    from rankers.common import candidate_table, raw_rows
    out, per_table = set(), {}
    for name in tables:
        tier, retier = int(name[1]), "retier" in name
        variant = "resample" if name.endswith("resample") else None
        d = candidate_table(tier, retier, ["condition", "molecule_id", "candidate_key", "position", "composition"], variant, top, tag)
        d = d[d["position"] <= g]
        if tier == 2 and molecules is not None:
            d = d[d["molecule_id"].isin(molecules)]
        cnt = d.groupby(["condition", "molecule_id", "composition"])["candidate_key"].transform("size")
        d = d[d["composition"].notna() & (cnt >= 2)]
        smiles = SC.key_smiles(tier, retier, variant, top, tag)
        rows = raw_rows(tier)
        spec = {mid: sorted({(sp.label, e) for sp in S.spectra_of(rows.get(mid)) for e in sp.energies}) for mid in d["molecule_id"].unique()}
        before = len(out)
        for mid, k in zip(d["molecule_id"], d["candidate_key"]):
            sm = smiles[k]
            for a, e in spec[mid]:
                out.add((sm, a, e))
        per_table[name] = {"molecules": int(d["molecule_id"].nunique()), "new_pairs_over_earlier_tables": len(out) - before}
    return out, per_table


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--top", type=int, default=300)
    ap.add_argument("--glacier-top", type=int, default=100)
    ap.add_argument("--tables", nargs="+", required=True)
    ap.add_argument("--molecules", default=None, help="restrict the tier-2 tables to these molecules")
    ap.add_argument("--processes", type=int, default=len(os.sched_getaffinity(0)))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--recheck", type=int, default=30, help="cached simulations of each label recomputed first")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default=None, help="the tables built with another ranker checkpoint, rerank_<table>_top<N>_<tag>.parquet")
    a = ap.parse_args()
    from multiprocessing import get_context
    import pyarrow.parquet as pq
    from predict.scorers.glacier._scorer import SIM_CACHE, sim_cache_dir
    from predict.scorers.glacier2 import _scorer as S
    from rankers import scope as SC
    from rankers.common import git_commit, read_ids
    cache = sim_cache_dir()
    if cache != SIM_CACHE:  # the remote's own cache (POLICY.md: GLACIER tables are compared only within one machine), appended like the default
        log(f"glacier2 presimulate: GLACIER_SIM_CACHE points to {cache}; reading and appending there")
    t0 = time.time()
    if a.tag is not None:
        from rankers.common import check_tag
        check_tag(a.tag)
    want, per_table = pairs_of(a.top, a.glacier_top, a.tables, read_ids(a.molecules) if a.molecules else None, a.tag)
    have = SC.cached_pairs(cache)
    todo = sorted(want - have)
    labels = {}
    for p in todo:
        labels[p[1]] = labels.get(p[1], 0) + 1
    rec = {"top": a.top, "glacier_top": a.glacier_top, "tables": list(a.tables), "molecules_file": a.molecules, "policy": S.ENERGY_POLICY,
           "k_mode": S.K_MODE, "n_mode": S.N_MODE, "pairs": len(want), "cached": len(want & have), "to_simulate": len(todo), "by_label": labels,
           "per_table": per_table, "tag": a.tag, "processes": a.processes, "threads": a.threads, "pairs_s": round(time.time() - t0, 1), "git_commit": git_commit()}
    log(f"glacier2 presimulate: {len(want):,} pairs, {len(want & have):,} cached, {len(todo):,} to simulate {labels} on {a.processes} x {a.threads} threads")
    ctx = get_context("spawn")
    with ctx.Pool(a.processes, initializer=_init, initargs=(a.threads,)) as pool:
        if a.recheck:
            sample = {}
            parts_all = sorted(cache.glob("part-*.parquet"))
            for f in parts_all[::-1][:40] + parts_all[:1]:  # the newest parts (glacier2's labels) and the first (glacier's own)
                t = pq.read_table(f).to_pydict()
                for s, ad, e, mz, it in zip(t["smiles"], t["adduct"], t["energy"], t["mz"], t["intensity"]):
                    if ad in S.SIM_ARGS or ad in ("[M+H]+", "[M+Na]+"):
                        lst = sample.setdefault(ad, [])
                        if len(lst) < a.recheck:
                            lst.append(((s, ad, e), mz, it))
            got = dict(pool.map(one, [p for v in sample.values() for p, _, _ in v], chunksize=5))
            diff, same, n = 0.0, True, 0
            for v in sample.values():
                for p, mz, it in v:
                    r = got[p]
                    n += 1
                    if (r is None) != (mz is None) or (r is not None and len(r[0]) != len(mz)):
                        same = False
                        continue
                    if r is not None:
                        diff = max(diff, float(np.max(np.abs(r[0] - np.asarray(mz)), initial=0)), float(np.max(np.abs(r[1] - np.asarray(it)), initial=0)))
            rec["recheck"] = {"simulations": n, "labels": {k: len(v) for k, v in sample.items()}, "same_peaks": same, "max_abs_difference": diff}
            log(f"glacier2 presimulate: recheck {rec['recheck']}")
            if not same or diff != 0.0:
                raise SystemExit("the workers' simulations differ from the cache's: nothing appended")
        t1 = time.time()
        buf, sims, parts = [], {}, []
        for n, (pair, v) in enumerate(pool.imap_unordered(one, todo, chunksize=20)):
            sims[pair] = v
            buf.append(pair)
            if len(buf) >= 5000:
                parts.append(SC.write_sim_part(buf, sims, cache).name)
                sims, buf = {}, []
                log(f"glacier2 presimulate: {n + 1:,}/{len(todo):,} ({time.time() - t1:.0f} s)")
        if buf:
            parts.append(SC.write_sim_part(buf, sims, cache).name)
    secs = time.time() - t1
    rec.update({"simulate_s": round(secs, 1), "ms_per_simulation_wall": round(1000 * secs / max(len(todo), 1), 2), "parts_written": parts,
                "total_s": round(time.time() - t0, 1), "finished": time.strftime("%Y-%m-%d %H:%M:%S")})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rec, indent=1) + "\n")
    log(f"glacier2 presimulate: {len(todo):,} simulations in {secs:.0f} s; parts {parts[:1]}..{parts[-1:]}")


if __name__ == "__main__":
    main()
