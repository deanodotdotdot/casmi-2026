"""Experiment 2: the class-3 channel read on a panel under its own class-3 view (results/evaluation/class3-absent/exp2/README.md).

Panels (--panel):
  cohort         the frozen cohort's dev part (results/evaluation/class3-absent/exp1/cohort.json); the view hides every
                 cohort molecule (dev and confirmation)
  multiplex      the comparison: the universe's multiplex products (fail C6) that pass C1-C5, C7 and C8, split by the
                 cohort's own scaffold rule; its dev part read, the view hiding the whole panel
  multiplexlike  the same for the molecules excluded by C6b only
  smoke          a smoke test of the code path: 20 seeded universe molecules excluded by C5 and C7 (enveda-180, NP-likeness
                 <= 0), never part of any reading
  t1check        a pipeline check: tier 1's dev would-be-3 molecules under the tier-1 class-3 condition
                 (benchmark.conditions), with tier1_queries.parquet; reproduces results/rankers/class3/read_c3.json's yield

The view (my panels): every library row whose metric key or InChIKey first block is a panel molecule's key or block is
hidden, and so is every row with the same peak list (benchmark/peak_hash.py's hash) as a hidden row; the panel's pool
rows are forbidden as candidates (they are the answers' library-only rows), every other pool row stays.

Per molecule: the analogue search the served path runs (predict.scorers.analogue AnalogueScorer.find) on its query spectra
in the visible library; the channel's candidates (predict.class3.channel.make_candidates: 20 relatives with the tier-A
pool cache's SMILES, pairs, 300 candidates) and features (base_features; ranker_columns with the final30 ranker), P by
predict/class3/channel_c3.json unchanged; the registered rule (slots 2, 5, 10; P >= 0.02; no library gate) through
predict.class3.channel.select with the pool's rows at the candidates' masses; the answer's reciprocal rank at its slot of
predict.merge.channel_insert over a base list as long as the pool's 10 ppm window at the molecule's mass (capped at 25),
or 0. Also the reading with the ranker-derived columns (rk_score, rk_rank, rk_z, rk_gap) set to NaN (information).

  MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec .venv/bin/python -I benchmark/class3_absent/read.py --panel cohort
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from benchmark.class3_absent.common import (BENCH_BUILD, BUILD, EXP1, INPUT, LIBRARY, MAX_QUERIES, POOL, ROOT, TEST_ADDUCTS,  # noqa: E402
                                            choose_queries, git_commit, log, scaffold_split, block_of)

CHECKPOINT = INPUT / "build" / "ranker" / "checkpoints" / "final" / "best.pt"
POOL_A = INPUT / "build" / "ranker" / "pool_A.parquet"
MODEL = ROOT / "predict" / "class3" / "channel_c3.json"
SLOTS, THRESHOLD = (2, 5, 10), 0.02
RELATIVES, MAX_CANDIDATES, PAIRS = 20, 300, True
RK = ("rk_score", "rk_rank", "rk_z", "rk_gap")
WINDOW_PPM, LIST = 10.0, 25
TORCH_THREADS = 4  # rankers/class3/table.py's (torch threads are numerics)
QUERY_COLUMNS = ["molecule_id", "spectrum_id", "ms2_mzs", "ms2_normalized_intensities", "base_peak_intensity", "adduct", "ionization_mode",
                 "instrument_type", "precursor_mz", "collision_energy_orig", "collision_energy_ev", "collision_energy_orig_units"]

_W: dict = {}


# ------------------------------------------------------------------------------------------------------------ the panels

def library_index() -> pd.DataFrame:
    return pq.read_table(LIBRARY, columns=["molecule_key", "inchikey14", "observation_key", "adduct", "instrument_class", "label_flags"]).to_pandas()


def excluded_panel(which: str) -> pd.DataFrame:
    """The comparison panels from the census: C1-C5, C7, C8 passed and C6 failed ("multiplex"), or C1-C6, C7, C8 passed and
    C6b failed ("multiplexlike"); split by common.scaffold_split."""
    from benchmark.class3_absent.cohort import MULTIPLEX_LIKE, RULE
    u = pd.read_parquet(BUILD / "census.parquet").merge(pd.read_parquet(BUILD / "nn_multiplex.parquet"), on="molecule_key", how="left")
    ok = {name.split()[0]: f(u).to_numpy(bool) for name, _, f in RULE}
    base = ok["C1"] & ok["C2"] & ok["C3"] & ok["C4"] & ok["C5"] & ok["C7"] & ok["C8"]
    if which == "smoke":
        sel = ok["C1"] & ok["C2"] & ok["C3"] & ok["C4"] & ~ok["C5"] & ~ok["C7"]
        p = u[sel].sample(20, random_state=0).reset_index(drop=True)
    else:
        sel = base & ~ok["C6"] if which == "multiplex" else base & ok["C6"] & ~ok["C6b"]
        p = u[sel].reset_index(drop=True)
    assert which != "multiplexlike" or (p["nn_multiplex"] >= MULTIPLEX_LIKE).all()
    p["split"] = "dev" if which == "smoke" else p["molecule_key"].map(scaffold_split(p["molecule_key"], p["scaffold"].fillna("")))
    p["block"] = [block_of(k, s or "") for k, s in zip(p["molecule_key"], p["scaffold"].fillna(""))]
    p["molecule_id"] = f"{which}_" + p["molecule_key"]
    return p


def cohort_panel() -> pd.DataFrame:
    import hashlib
    text = (EXP1 / "cohort.json").read_bytes()
    want = (EXP1 / "cohort.sha256").read_text().split()[0]
    if hashlib.sha256(text).hexdigest() != want:
        raise SystemExit("cohort.json does not match cohort.sha256")
    from benchmark.class3_absent.cohort import read_cohort
    return read_cohort(EXP1 / "cohort.json")


def query_rows(panel: pd.DataFrame, lib: pd.DataFrame, frozen: bool) -> pd.DataFrame:
    """The panel's query spectra as rows of test.parquet's schema (the library's own cleaned rows, never cleaned again):
    the frozen observation keys (cohort) or common.choose_queries over the unflagged test-adduct rows."""
    if frozen:
        want = {o: mid for mid, obs in zip(panel["molecule_id"], panel["query_observation_keys"]) for o in json.loads(obs)}
    else:
        sub = lib[lib["molecule_key"].isin(set(panel["molecule_key"])) & lib["adduct"].isin(TEST_ADDUCTS) & lib["label_flags"].isna()]
        mid_of = dict(zip(panel["molecule_key"], panel["molecule_id"]))
        want = {}
        for k, g in sub.groupby("molecule_key"):
            for o in g.loc[choose_queries(g, MAX_QUERIES), "observation_key"]:
                want[o] = mid_of[k]
    t = pq.read_table(LIBRARY, columns=["observation_key", "ms2_mzs", "ms2_normalized_intensities", "base_peak_intensity", "adduct", "ionization_mode",
                                        "instrument_type", "instrument_class", "precursor_mz", "collision_energy_orig", "collision_energy_ev",
                                        "collision_energy_orig_units"], filters=[("observation_key", "in", sorted(want))]).to_pandas()
    t["molecule_id"] = t["observation_key"].map(want)
    t["spectrum_id"] = t["observation_key"]
    return t.sort_values(["molecule_id", "spectrum_id"]).reset_index(drop=True)


def write_queries(q: pd.DataFrame, path: Path) -> None:
    schema = pq.read_schema(INPUT / "data" / "competition" / "test.parquet").remove_metadata()

    def column(name):
        typ = schema.field(name).type
        vals = q[name].tolist()
        if pa.types.is_list(typ):
            vals = [None if v is None or (isinstance(v, float) and np.isnan(v)) else [float(x) for x in v] for v in vals]
        elif pa.types.is_string(typ) or pa.types.is_large_string(typ):
            vals = [None if v is None or (isinstance(v, float) and np.isnan(v)) else str(v) for v in vals]
        return pa.array(vals, type=typ)
    pq.write_table(pa.table({n: column(n) for n in schema.names}, schema=schema), path)


def visible_mask(lib: pd.DataFrame, hidden: set) -> tuple[np.ndarray, dict]:
    """Rows hidden by metric key or InChIKey block, and their peak twins under any key (benchmark/peak_hash.py's hash)."""
    hid = lib["molecule_key"].isin(hidden).to_numpy() | lib["inchikey14"].isin(hidden).to_numpy()
    ph = pd.read_parquet(BENCH_BUILD / "peak_hash.parquet")
    h = lib["observation_key"].map(dict(zip(ph["observation_key"], ph["peak_hash"])))
    hh = set(h[hid].dropna())
    twin = h.isin(hh).to_numpy() & ~hid
    return ~(hid | twin), {"hidden_rows": int(hid.sum()), "peak_twin_rows": int(twin.sum()),
                            "peak_twin_keys": int(lib.loc[twin, "molecule_key"].nunique()), "visible_rows": int((~(hid | twin)).sum())}


# ------------------------------------------------------------------------------------------------------- the generator

def _init() -> None:
    from predict.class3.generate import Generator
    from predict.scorers.analogue import LOCAL_STRUCTURES, Structures
    t = pd.read_parquet(POOL_A, columns=["molecule_key", "smiles"])
    _W.update(gen=Generator(), structures=Structures(LOCAL_STRUCTURES), smiles=dict(zip(t["molecule_key"], t["smiles"])))


def _work(job: tuple) -> tuple:
    """One molecule (rankers/class3/table.py's _work): candidates, base features, the answer labels, seconds."""
    from predict.class3.channel import base_features, make_candidates
    from rankers.class3.oracle import is_answer
    mid, analogues, mass, rows, n_spectra, answer = job
    t0 = time.time()
    cands = make_candidates(_W["gen"], analogues, _W["smiles"].get, mass, RELATIVES, PAIRS, MAX_CANDIDATES)
    X = base_features(cands, analogues, _W["structures"], rows, n_spectra)
    lab = [is_answer(c.smiles, answer) for c in cands]
    return mid, cands, X, lab, time.time() - t0


def window_lengths(masses: dict) -> dict:
    """{molecule_id: distinct pool keys (tiers A and B) within WINDOW_PPM of its query mass}, the base list's length bound."""
    from pool.windows import read_windows
    m = np.array(sorted(set(masses.values())))
    t = read_windows(POOL, m, WINDOW_PPM, tiers="AB", columns=("molecule_key", "exact_mass", "tier"))
    pm = t.column("exact_mass").to_numpy()
    keys = np.array(t.column("molecule_key").to_pylist(), dtype=object)
    o = np.argsort(pm)
    pm, keys = pm[o], keys[o]
    out = {}
    for mid, M in masses.items():
        lo, hi = np.searchsorted(pm, [M * (1 - WINDOW_PPM * 1e-6), M * (1 + WINDOW_PPM * 1e-6)])
        out[mid] = len(set(keys[lo:hi]))
    return out


def answer_position(chosen, answer_keys: set, base_len: int) -> tuple[int, int]:
    """(the slot rank of the answer among the chosen, 1-based, 0 when absent; its position in the final list)."""
    from predict.merge import channel_insert
    idx = next((i for i, c in enumerate(chosen) if c.key in answer_keys or c.inchikey14 in answer_keys), None)
    if idx is None:
        return 0, 0
    base = [f"b{i}" for i in range(min(base_len, LIST))]
    out = channel_insert(base, [f"c{i}" for i in range(len(chosen))], SLOTS, limit=LIST)
    tag = f"c{idx}"
    return idx + 1, (out.index(tag) + 1 if tag in out else 0)


# ------------------------------------------------------------------------------------------------------------- the read

def run(panel: pd.DataFrame, rows: pd.DataFrame, visible: np.ndarray, forbidden: frozenset, answer_keys: dict, processes: int, tag: str) -> pd.DataFrame:
    """Per molecule of `panel` (molecule_id, smiles): the analogue search, the channel's candidates and P, the rule's
    choice and the answer's reciprocal rank (and the same with the ranker columns neutralised)."""
    import torch
    from predict.class3.channel import FEATURES, ChannelModel, StructureEmbedder, ordered, ranker_columns, select
    from predict.class3.generate import pool_rows_near
    from predict.merge import load_params, molecule_query
    from predict.rerank import molecule_context
    from predict.scorers import Context, MoleculeInput
    from predict.scorers.analogue import AnalogueScorer
    from predict.search import Library
    from ranker.model import PairModel
    from ranker.score import embed_queries, load_queries as load_ranker_queries
    t0 = time.time()
    torch.set_num_threads(TORCH_THREADS)
    lib = Library(LIBRARY)
    rows_of = {m: g.reset_index(drop=True) for m, g in rows.groupby("molecule_id", sort=False)}
    mids = [m for m in panel["molecule_id"] if m in rows_of]
    scorer = AnalogueScorer()
    ctx = Context("benchmark", library=lib, index=None, visible=visible, processes=processes, log=log, key=("c3-absent", tag))
    found = scorer.find([MoleculeInput(m, rows_of[m], [], []) for m in mids], ctx)
    t_search = time.time() - t0
    log(f"{tag}: analogues for {sum(bool(v) for v in found.values()):,} of {len(mids):,} molecules ({t_search:.0f} s)")
    qpath = BUILD / f"queries_{tag}.parquet"
    write_queries(rows, qpath)
    rq = load_ranker_queries(qpath)
    model = PairModel.load(CHECKPOINT, "cpu")[0]
    flat_ids = [m for m in mids if m in rq]
    emb = embed_queries(model, [s for m in flat_ids for s in rq[m]], "cpu")
    starts = np.r_[0, np.cumsum([len(rq[m]) for m in flat_ids])].astype(int)
    params = load_params()
    contexts = {m: molecule_context(molecule_query(m, rq[m], emb[starts[i]:starts[i + 1]], params, log), rq[m]) for i, m in enumerate(flat_ids)}
    smiles_of = dict(zip(panel["molecule_id"], panel["smiles"]))
    jobs = [(m, found.get(m, {}), contexts[m].query.mass, rows_of[m], contexts[m].n_spectra, smiles_of[m]) for m in flat_ids]
    embedder = StructureEmbedder(model)
    cm = ChannelModel.read(MODEL)
    res = {}
    with get_context("spawn").Pool(processes, initializer=_init) as pool:
        for mid, cands, X, lab, sec in pool.imap(_work, jobs, chunksize=4):
            e, ok = embedder.embed([c.smiles for c in cands]) if cands else (np.zeros((0, 1)), np.zeros(0, bool))
            X = ranker_columns(X, e, ok, contexts[mid].query)
            Xn = X.copy()
            Xn[:, [FEATURES.index(c) for c in RK]] = np.nan
            p, pn = (cm.proba(X, cands), cm.proba(Xn, cands)) if cands else (np.zeros(0), np.zeros(0))
            res[mid] = (cands, np.asarray(lab, bool), p, pn, sec)
    t_gen = time.time() - t0 - t_search
    masses = sorted({round(c.mass, 6) for cands, lab, p, pn, _ in res.values() for c, q, r in zip(cands, p, pn) if max(q, r) >= THRESHOLD})
    prow = pool_rows_near(POOL, masses) if masses else {}
    wl = window_lengths({m: contexts[m].query.mass for m in flat_ids})
    out = []
    for mid in flat_ids:
        cands, lab, p, pn, sec = res[mid]
        akeys = answer_keys[mid]
        rec = {"molecule_id": mid, "n_spectra": contexts[mid].n_spectra, "query_mass": contexts[mid].query.mass, "n_analogues": len(found.get(mid, {})),
               "top_sim": max((v[0] for v in found.get(mid, {}).values()), default=np.nan), "n_candidates": len(cands), "reached": bool(lab.any()),
               "window_keys": wl[mid], "seconds": sec}
        for name, pp in (("", p), ("neutral_", pn)):
            sc = ordered(cands, pp)
            rank = next((i + 1 for i, (c, _) in enumerate(sc) if lab[cands.index(c)]), 0)
            ch = select(sc, THRESHOLD, len(SLOTS), prow, forbidden)
            slot_rank, pos = answer_position(ch, akeys, wl[mid])
            rec.update({f"{name}answer_rank_by_p": rank, f"{name}answer_p": float(max((q for q, y in zip(pp, lab) if y), default=np.nan)),
                        f"{name}n_inserted": len(ch), f"{name}answer_inserted": slot_rank > 0, f"{name}position": pos,
                        f"{name}rr": 1.0 / pos if pos else 0.0})
        out.append(rec)
    d = pd.DataFrame(out)
    d.attrs["seconds"] = {"search": round(t_search, 1), "generation_features": round(t_gen, 1), "total": round(time.time() - t0, 1)}
    log(f"{tag}: reached {int(d['reached'].sum())} of {len(d)}, inserted the answer for {int(d['answer_inserted'].sum())}, MRR {d['rr'].mean():.4f} "
        f"({time.time() - t0:.0f} s)")
    return d


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--panel", choices=["cohort", "multiplex", "multiplexlike", "t1check", "smoke"], required=True)
    ap.add_argument("--processes", type=int, default=len(os.sched_getaffinity(0)))
    ap.add_argument("--limit", type=int, default=0, help="the first N dev molecules only (a smoke run, written under build/)")
    args = ap.parse_args()
    t0 = time.time()
    lib = library_index()
    if args.panel == "t1check":
        from benchmark.conditions import hidden_candidate_keys, library_mask
        from rankers.realistic import dev_mask, group_masks
        a = pd.read_parquet(BENCH_BUILD / "tier1_answers.parquet", columns=["molecule_id", "molecule_key", "inchikey14", "smiles"])
        a["molecule_id"] = a["molecule_id"].astype(str)
        a = a[dev_mask(a["molecule_id"].to_numpy())].reset_index(drop=True)
        dev = a[group_masks(a["molecule_id"].to_numpy())["would-be 3"]].reset_index(drop=True)
        q = pd.read_parquet(BENCH_BUILD / "tier1_queries.parquet")
        q["molecule_id"] = q["molecule_id"].astype(str)
        rows = q[q["molecule_id"].isin(set(dev["molecule_id"]))].reset_index(drop=True)
        visible = library_mask(lib["molecule_key"].to_numpy(), lib["observation_key"].to_numpy(), 1, "class3")
        view = {"visible_rows": int(visible.sum()), "mask": "benchmark.conditions.library_mask(tier 1, class3)"}
        forbidden = frozenset(hidden_candidate_keys(1, "class3"))
        akeys = {m: {k, b} for m, k, b in zip(dev["molecule_id"], dev["molecule_key"], dev["inchikey14"])}
    else:
        p = cohort_panel() if args.panel == "cohort" else excluded_panel(args.panel)
        hidden = set(p["molecule_key"]) | {b for bl in p["blocks"] for b in json.loads(bl)}
        dev = p[p["split"] == "dev"].reset_index(drop=True)
        if args.limit:
            dev = dev.head(args.limit)
        rows = query_rows(dev, lib, frozen=args.panel == "cohort")
        visible, view = visible_mask(lib, hidden)
        forbidden = frozenset(hidden)
        akeys = {m: {k, *json.loads(bl)} for m, k, bl in zip(dev["molecule_id"], dev["molecule_key"], dev["blocks"])}
    log(f"{args.panel}: {len(dev):,} dev molecules, {len(rows):,} query spectra; view {view}")
    d = run(dev, rows, visible, forbidden, akeys, args.processes, args.panel + (f"_limit{args.limit}" if args.limit else ""))
    keep = [c for c in dev.columns if c in ("molecule_id", "molecule_key", "block", "stratum", "source", "chem_class", "in_tier1", "ranker_split",
                                            "primary_lib", "exact_mass", "n_tims", "n_tims_test_adduct_unflagged", "nn_multiplex")]
    d = dev[keep].merge(d, on="molecule_id", how="right")
    out = BUILD / f"read_{args.panel}{'_limit' + str(args.limit) if args.limit else ''}.parquet"
    d.to_parquet(out, index=False)
    meta = {"panel": args.panel, "git_commit": git_commit(), "molecules": int(len(d)), "query_spectra": int(len(rows)), "view": view,
            "forbidden_keys": len(forbidden), "seconds": d.attrs.get("seconds"), "wall_s": round(time.time() - t0, 1),
            "settings": {"slots": SLOTS, "threshold": THRESHOLD, "gate_library": False, "relatives": RELATIVES, "max_candidates": MAX_CANDIDATES,
                         "pairs": PAIRS, "model": str(MODEL.relative_to(ROOT)), "checkpoint": str(CHECKPOINT), "torch_threads": TORCH_THREADS,
                         "window_ppm": WINDOW_PPM, "processes": args.processes}}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1, default=str) + "\n")
    log(f"wrote {out}")


if __name__ == "__main__":
    main()
