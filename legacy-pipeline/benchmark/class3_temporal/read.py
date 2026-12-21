"""Experiment 2: the class-3 channel read on the panel's dev part (the rule: exp2/rule.json, committed first).

Stages (outputs in build/class3_temporal/, the records in results/evaluation/class3-temporal/exp2/):
  queries    the dev part's query spectra in test.parquet's schema (tier1_queries.parquet's), straight from the cleaned
             table: the rows are already cleaned and are never cleaned again (predict.scorers' contract; tier 1's query
             rows are the cleaned table's rows the same way, benchmark/build.py write_tier). molecule_id = metric key;
             instrument_type is the row's own (tier 1 writes timsTOF because all its rows are timsTOF)
  analogues  per view (asof, exact, loo): the analogue search of the served path (predict.scorers.analogue
             AnalogueScorer.find, as rankers/class3/dump.py calls it) over the view's visible library rows, every
             molecule's query rows as MoleculeInput(rows=..., keys=[], smiles=[]); loo searches the whole library and
             drops each molecule's own keys from its analogues (at most 99 left instead of 100)
  tables     per view: rankers/class3/table.py's own workers (the generator on the first 20 analogues with a SMILES, the
             pre-order to 300, base_features) and, in this process, the ranker's columns (the query embeddings and
             StructureEmbedder, torch at table.py's 4 threads); labels by rankers.class3.oracle.is_answer
  read       predict/class3/channel_c3.json's P (unchanged), the registered rule (slots 2, 5, 10; P >= 0.02; one per metric
             key; none a pool row the view leaves visible at the candidate's own mass; no library gate), the answer's
             reciprocal rank by metric key (benchmark.scorer.key_and_composition: key and heavy-atom composition), reach and
             rank given reach, the 95 % bootstrap over scaffold clusters by stratum, under both views; the same with the
             ranker-derived columns (rk_*) set to NaN as information

  .venv/bin/python -I benchmark/class3_temporal/read.py --stage all
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from benchmark.class3_temporal import BENCH, BUILD, EXP2, INPUT_ROOT, LIBRARY, POOL, ROOT  # noqa: E402

VIEWS = ("asof", "exact", "loo")
SLOTS = (2, 5, 10)
THRESHOLD = 0.02
MODEL = ROOT / "predict" / "class3" / "channel_c3.json"
RK = ("rk_score", "rk_rank", "rk_z", "rk_gap")
BOOT, SEED = 2000, 0
WBA_MRR, WB3_MRR = 0.0943, 0.0051  # tier 1's dev class-3 readings (results/rankers/class3/README.md, read_c3.json)
WBA_REACH, WB3_REACH = 205 / 894, 15 / 1010  # the answer generated with the real analogues (the same README's yield table)
TIERC_PER_COVERED = 0.374  # tier C's would-be-3 reading per covered molecule (results/rankers/tierc/README.md)
QUERIES = BUILD / "panel_queries.parquet"
MANIFEST = ROOT / "results" / "evaluation" / "class3-temporal" / "exp1" / "panel_manifest.json"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def dev_molecules() -> pd.DataFrame:
    from benchmark.class3_temporal.panel import load_panel
    p = pd.DataFrame(load_panel()["molecules"])
    return p[p["split"] == "dev"].reset_index(drop=True)


# --------------------------------------------------------------------------------------------------------- queries

def stage_queries() -> Path:
    import pyarrow as pa
    import pyarrow.dataset as ds
    import pyarrow.parquet as pq
    p = dev_molecules()
    mol_of = {k: m for m, ks in zip(p["molecule_key"], p["query_observation_keys"]) for k in ks}
    schema = pq.read_schema(BENCH / "tier1_queries.parquet").remove_metadata()
    cols = [c for c in schema.names if c not in ("molecule_id", "spectrum_id")] + ["observation_key", "molecule_key"]
    t = ds.dataset(LIBRARY).to_table(columns=cols, filter=ds.field("observation_key").isin(sorted(mol_of))).to_pandas()
    if len(t) != len(mol_of) or not (t["observation_key"].map(mol_of) == t["molecule_key"]).all():
        raise SystemExit("the panel's query observation keys do not match the cleaned table")
    t["molecule_id"] = t["observation_key"].map(mol_of)
    t["spectrum_id"] = ["s_" + hashlib.sha256(k.encode()).hexdigest()[:10] for k in t["observation_key"]]
    t = t.sort_values(["molecule_id", "spectrum_id"]).reset_index(drop=True)
    arrays = {}
    for n in schema.names:
        typ = schema.field(n).type
        vals = t[n].tolist()
        if pa.types.is_list(typ):
            vals = [None if v is None or (isinstance(v, float) and np.isnan(v)) else [float(x) for x in v] for v in vals]
        elif pa.types.is_string(typ) or pa.types.is_large_string(typ):
            vals = [None if v is None or (isinstance(v, float) and np.isnan(v)) else str(v) for v in vals]
        arrays[n] = pa.array(vals, type=typ)
    pq.write_table(pa.table(arrays, schema=schema), QUERIES, compression="zstd")
    t[["molecule_id", "spectrum_id", "observation_key"]].to_parquet(BUILD / "panel_queries_meta.parquet", index=False)
    log(f"queries: {len(t):,} spectra of {t['molecule_id'].nunique():,} dev molecules")
    return QUERIES


def query_rows() -> dict:
    df = pd.read_parquet(QUERIES)
    return {mid: g.reset_index(drop=True) for mid, g in df.groupby("molecule_id", sort=False)}


# ------------------------------------------------------------------------------------------------------- analogues

def stage_analogues(processes: int) -> dict:
    from benchmark.class3_temporal.panel import load_panel
    from benchmark.class3_temporal.views import panel_views
    from predict.scorers import Context, MoleculeInput
    from predict.scorers.analogue import SCORER as ANALOGUE
    from predict.search import Library
    t0 = time.time()
    lib = Library(LIBRARY)
    log(f"library {lib.n:,} rows ({time.time() - t0:.0f} s)")
    views = panel_views(load_panel())
    from benchmark.class3_temporal.views import own_keys
    own = {m["molecule_key"]: own_keys(m) for m in dev_molecules().to_dict("records")}
    rows_of = query_rows()
    mols = [MoleculeInput(mid, rows_of[mid], [], []) for mid in rows_of]
    rec = {}
    for name in VIEWS:
        t1 = time.time()
        visible = views[name].library_visible(lib.molecule_key)
        ctx = Context("benchmark", library=lib, index=None, visible=visible, processes=processes, log=log, key=("c3-temporal", name))
        found = ANALOGUE.find(mols, ctx)
        found = {mid: {k: v for k, v in an.items() if k not in own[mid]} for mid, an in found.items()}  # loo: its own key
        recs = [(mid, r + 1, k, *v) for mid, an in found.items() for r, (k, v) in enumerate(an.items())]
        df = pd.DataFrame(recs, columns=["molecule_id", "rank", "key", "sim", "cos", "ent", "dm"])
        df.to_parquet(BUILD / f"analogues_{name}.parquet", index=False)
        leaked = set(df["key"]) & views[name].library_hidden
        if leaked:
            raise SystemExit(f"{name}: {len(leaked)} hidden library molecules among the analogues")
        rec[name] = {"visible_rows": int(visible.sum()), "seconds": round(time.time() - t1, 1), "molecules_with_analogues": int(df["molecule_id"].nunique()),
                     "analogues_median": float(df.groupby("molecule_id").size().median()) if len(df) else 0.0}
        log(f"analogues {name}: {rec[name]}")
    (BUILD / "analogues.json").write_text(json.dumps(rec, indent=1) + "\n")
    return rec


# ---------------------------------------------------------------------------------------------------------- tables

def stage_tables(processes: int) -> dict:
    import torch
    from predict.class3.channel import FEATURES, StructureEmbedder, combo_label, ranker_columns
    from predict.class3.generate import inchikey14
    from predict.merge import load_params, molecule_query
    from predict.rerank import molecule_context
    from ranker.model import PairModel
    from ranker.score import embed_queries, load_queries
    from rankers.class3.table import MAX_CANDIDATES, PAIRS, RELATIVES, _init, _work, analogues_of
    t0 = time.time()
    p = dev_molecules()
    answer_of = dict(zip(p["molecule_key"], p["smiles"]))
    params = load_params()
    model = PairModel.load(INPUT_ROOT / "build" / "ranker" / "checkpoints" / "final" / "best.pt", "cpu")[0]
    torch.set_num_threads(4)  # rankers/class3/table.py's numerics
    rq = load_queries(QUERIES)
    ids = sorted(rq)
    flat = [s for m in ids for s in rq[m]]
    emb = embed_queries(model, flat, "cpu")
    starts = np.r_[0, np.cumsum([len(rq[m]) for m in ids])].astype(int)
    pos = {m: i for i, m in enumerate(ids)}
    contexts = {m: molecule_context(molecule_query(m, rq[m], emb[starts[pos[m]]:starts[pos[m] + 1]], params, log), rq[m]) for m in ids}
    rows_of = query_rows()
    embedder = StructureEmbedder(model)
    rec = {"embedding_s": round(time.time() - t0, 1)}
    for name in VIEWS:
        t1 = time.time()
        an = analogues_of(0, "", BUILD / f"analogues_{name}.parquet")
        jobs = [(m, an.get(m, {}), contexts[m].query.mass, rows_of[m], contexts[m].n_spectra, answer_of[m]) for m in ids]
        parts = []
        with get_context("spawn").Pool(processes, initializer=_init, initargs=(RELATIVES, MAX_CANDIDATES, PAIRS)) as pool:
            for mid, smiles, masses, provs, X, lab, _, _ in pool.imap(_work, jobs, chunksize=4):
                if not smiles:
                    continue
                e, ok = embedder.embed(smiles)
                X = ranker_columns(X, e, ok, contexts[mid].query)
                df = pd.DataFrame(X, columns=list(FEATURES))
                df.insert(0, "molecule_id", mid)
                df.insert(1, "smiles", smiles)
                df.insert(2, "mass", masses)
                df.insert(3, "combos", [json.dumps(sorted({combo_label(pv[2]) for pv in pr})) for pr in provs])
                df.insert(4, "provenance", [json.dumps(pr) for pr in provs])
                df.insert(5, "is_answer", lab)
                parts.append(df)
        t = pd.concat(parts, ignore_index=True)
        t.insert(3, "ik14", [inchikey14(s) for s in t["smiles"]])
        t.to_parquet(BUILD / f"cands_{name}.parquet", index=False)
        rec[name] = {"molecules": len(jobs), "rows": len(t), "molecules_with_candidates": int(t["molecule_id"].nunique()),
                     "seconds": round(time.time() - t1, 1)}
        log(f"table {name}: {rec[name]}")
    pd.DataFrame({"molecule_id": ids, "mass": [contexts[m].query.mass for m in ids], "n_spectra": [contexts[m].n_spectra for m in ids]}).to_parquet(
        BUILD / "contexts.parquet", index=False)
    (BUILD / "tables.json").write_text(json.dumps(rec, indent=1) + "\n")
    return rec


# ------------------------------------------------------------------------------------------------------------ read

def visible_pool_rows(view, masses) -> dict:
    """{pool key: its rows' exact masses} of the pool rows within 1 ppm of `masses` that `view` leaves visible
    (predict.class3.generate.pool_rows_near's map, the view's hidden rows left out)."""
    from pool.windows import read_windows
    masses = np.asarray(sorted(set(float(m) for m in masses)), np.float64)
    out: dict = {}
    if len(masses) == 0:
        return out
    t = read_windows(POOL, masses, 1.0, tiers="AB", columns=("molecule_key", "exact_mass", "tier", "cid", "in_coconut"))
    keys = np.asarray(t.column("molecule_key").to_pylist(), object)
    hid = view.pool_hidden(keys, t.column("cid").to_numpy(), t.column("in_coconut").to_numpy(zero_copy_only=False))
    for k, m, h in zip(keys, t.column("exact_mass").to_numpy(), hid):
        if not h:
            out.setdefault(k, []).append(float(m))
    return out


def per_molecule(t: pd.DataFrame, p: np.ndarray, ids, answer: dict, pool_rows: dict, own: dict) -> pd.DataFrame:
    """Per molecule: reach, the answer's rank by P among the candidates, the chosen candidates and the reciprocal rank.
    `own` maps each molecule to its own keys (its metric key and aliases): never a visible pool row for it (loo)."""
    from benchmark.scorer import key_and_composition
    from predict.class3.channel import ordered, select
    from rankers.class3.common import candidates_of
    t = t.assign(_p=p)
    akey = {m: key_and_composition(s) for m, s in answer.items()}
    rows = []
    groups = dict(tuple(t.groupby("molecule_id", sort=False)))
    for m in ids:
        g = groups.get(m)
        rec = {"molecule_key": m, "n_candidates": 0, "reached": False, "answer_rank": np.nan, "answer_p": np.nan, "n_chosen": 0, "rr": 0.0, "slot": 0}
        if g is not None:
            cands = candidates_of(g)
            sc = ordered(cands, g["_p"].to_numpy())
            lab = dict(zip(g["smiles"], g["is_answer"]))
            rank = next((i + 1 for i, (c, _) in enumerate(sc) if lab[c.smiles]), None)
            chosen = select(sc, THRESHOLD, len(SLOTS), pool_rows, own[m])
            hit = next((j for j, c in enumerate(chosen) if key_and_composition(c.smiles) == akey[m] and akey[m][0] is not None), None)
            rec.update(n_candidates=len(g), reached=rank is not None, answer_rank=rank if rank else np.nan,
                       answer_p=float(sc[rank - 1][1]) if rank else np.nan, n_chosen=len(chosen),
                       rr=1.0 / SLOTS[hit] if hit is not None else 0.0, slot=SLOTS[hit] if hit is not None else 0)
        rows.append(rec)
    return pd.DataFrame(rows)


def cluster_boot(v: np.ndarray, groups: np.ndarray, n: int = BOOT, seed: int = SEED) -> tuple[float, float, float]:
    """(mean, 2.5 %, 97.5 %) of the mean of `v`, resampling the clusters `groups` with replacement."""
    v = np.asarray(v, np.float64)
    if len(v) == 0:
        return (np.nan, np.nan, np.nan)
    u, inv = np.unique(groups, return_inverse=True)
    s, c = np.bincount(inv, v, len(u)), np.bincount(inv, minlength=len(u)).astype(np.float64)
    rng = np.random.default_rng(seed)
    w = np.stack([np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u)) for _ in range(n)]).astype(np.float64)
    means = (w @ s) / (w @ c)
    return float(v.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarise(d: pd.DataFrame, groups: np.ndarray) -> dict:
    r = d["reached"].to_numpy(float)
    reached = d[d["reached"]]
    return {"n": int(len(d)), "mrr": [round(x, 4) for x in cluster_boot(d["rr"].to_numpy(), groups)],
            "reach": [round(x, 4) for x in cluster_boot(r, groups)], "reached": int(r.sum()),
            "answer_first_given_reach": int((reached["answer_rank"] == 1).sum()), "answer_within_3_given_reach": int((reached["answer_rank"] <= 3).sum()),
            "mrr_within_candidates_given_reach": round(float((1.0 / reached["answer_rank"]).mean()), 4) if len(reached) else None,
            "put_in": int((d["slot"] > 0).sum()), "slots": {str(s): int((d["slot"] == s).sum()) for s in SLOTS},
            "molecules_taking_candidates": int((d["n_chosen"] > 0).sum()), "with_candidates": int((d["n_candidates"] > 0).sum()),
            "rr_sd": round(float(d["rr"].std(ddof=1)), 4) if len(d) > 1 else None}


def power(sd: float, deff: float, delta: float = 0.03) -> dict:
    """Molecules for 80 % power at a two-sided 5 % level to resolve a paired class-3 difference `delta`: one-sample
    (a channel against a base that scores 0 on class 3, the per-molecule sd of its RR) and two independent channels'
    paired difference (sd * sqrt(2), no correlation), each times the scaffold clustering's design effect."""
    z = 1.959964 + 0.841621
    one = (z * sd / delta) ** 2 * deff
    two = (z * sd * np.sqrt(2) / delta) ** 2 * deff
    return {"delta": delta, "sd": round(sd, 4), "design_effect": round(deff, 3), "n_one_sample": int(np.ceil(one)), "n_two_channels": int(np.ceil(two))}


def stage_read() -> dict:
    from benchmark.class3_temporal.novelty import STRATA, stratum_mask
    from benchmark.class3_temporal.panel import load_panel
    from benchmark.class3_temporal.views import panel_views
    from predict.class3.channel import COL, FEATURES, ChannelModel
    from rankers.class3.common import candidates_of
    t0 = time.time()
    panel = load_panel()
    views = panel_views(panel)
    p = dev_molecules()
    ids = p["molecule_key"].tolist()
    answer = dict(zip(p["molecule_key"], p["smiles"]))
    groups = p["split_group"].to_numpy(object)
    from benchmark.class3_temporal.views import own_keys
    own = {m["molecule_key"]: own_keys(m) for m in p.to_dict("records")}
    model = ChannelModel.read(MODEL)
    rec = {"panel_sha256": json.loads(MANIFEST.read_text())["sha256"],
           "model": str(MODEL.relative_to(ROOT)), "model_md5": hashlib.md5(MODEL.read_bytes()).hexdigest(), "rule": {"slots": SLOTS, "threshold": THRESHOLD},
           "bootstrap": {"resamples": BOOT, "seed": SEED, "clusters": "generic Murcko scaffold (acyclic: one per molecule)"}, "views": {}}
    per_all = []
    for name in VIEWS:
        t = pd.read_parquet(BUILD / f"cands_{name}.parquet")
        X = t[list(FEATURES)].to_numpy(np.float64)
        cands = candidates_of(t)
        P = model.proba(X, cands)
        Xn = X.copy()
        Xn[:, [COL[c] for c in RK]] = np.nan
        Pn = model.proba(Xn, cands)
        pool_rows = visible_pool_rows(views[name], t.loc[(P >= THRESHOLD) | (Pn >= THRESHOLD), "mass"].to_numpy())
        out = {}
        for label, pp in (("channel", P), ("ranker_neutralised", Pn)):
            d = per_molecule(t, pp, ids, answer, pool_rows, own)
            d["view"], d["reading"] = name, label
            per_all.append(d)
            g = {}
            for s, expr in STRATA.items():
                m = stratum_mask(p, expr)
                if m.sum():
                    g[s] = summarise(d[m].reset_index(drop=True), groups[m])
            out[label] = g
        rec["views"][name] = out
        h = out["channel"]["headline"]
        log(f"{name}: all {out['channel']['all']['mrr']} reach {out['channel']['all']['reach']}; headline {h['mrr']} reach {h['reach']}")
    per = pd.concat(per_all, ignore_index=True)
    per.to_csv(EXP2 / "per_molecule.csv", index=False)
    # power: the asof headline reading's per-molecule sd and the scaffold clustering's design effect
    d = per[(per["view"] == "asof") & (per["reading"] == "channel")].set_index("molecule_key").loc[ids]
    rec["power"] = {}
    for s in ("all", "headline"):
        m = stratum_mask(p, STRATA[s])
        v, gr = d["rr"].to_numpy()[m], groups[m]
        lo, hi = cluster_boot(v, gr)[1:]
        iid = np.random.default_rng(SEED)
        means = [v[iid.integers(0, len(v), len(v))].mean() for _ in range(BOOT)]
        ilo, ihi = np.percentile(means, [2.5, 97.5])
        deff = ((hi - lo) / (ihi - ilo)) ** 2 if ihi > ilo else 1.0
        rec["power"][s] = power(float(v.std(ddof=1)), max(1.0, float(deff)))
    # the board's tier-C reading: the multiplex share of the dev answers and the tier-C gain it implies
    rec["board_consistency"] = {}
    for s in ("all", "headline", "np_like"):
        m = stratum_mask(p, STRATA[s])
        share = float(p.loc[m, "multiplex"].mean())
        rec["board_consistency"][s] = {"n": int(m.sum()), "multiplex": int(p.loc[m, "multiplex"].sum()), "share": round(share, 4),
                                       "tierc_class3_gain_bound_per_covered_0.374": round(share * TIERC_PER_COVERED, 4), "tierc_class3_gain_bound_trivial": round(share, 4),
                                       "implied_board_at_p3_0.3": round(0.3 * share * TIERC_PER_COVERED, 4),
                                       "consistent_with_board": bool(0.3 * share * TIERC_PER_COVERED < 0.03)}
    # the pre-registered comparison with the tier-1 proxies (asof, headline)
    h = rec["views"]["asof"]["channel"]["headline"]
    mrr, lo, hi = h["mrr"]
    reach = h["reach"][0]
    out_mrr = (mrr < WB3_MRR and hi < WB3_MRR) or (mrr > WBA_MRR and lo > WBA_MRR)
    out_reach = reach < WB3_REACH / 2 or reach > WBA_REACH * 2
    rec["verdict"] = {"headline_asof_mrr": h["mrr"], "headline_asof_reach": h["reach"], "proxies_mrr": [WB3_MRR, WBA_MRR],
                      "proxies_reach": [WB3_REACH, WBA_REACH], "mrr_outside_span": bool(out_mrr), "reach_beyond_factor_2": bool(out_reach),
                      "disagrees_with_tier1_proxies": bool(out_mrr or out_reach)}
    rec["seconds"] = round(time.time() - t0, 1)
    (EXP2 / "read.json").write_text(json.dumps(rec, indent=1) + "\n")
    return rec


FATTY = ("N-acyl amino acid (fatty acyl)", "fatty-acid ester", "N-acyl amine (fatty acyl)")


def stage_posthoc() -> dict:
    """Information written after read.json (not in the rule): the same readings over groups that experiment 1's post-hoc
    description (describe_panel.csv) suggested: the fatty-acyl conjugate series, the headline's ring-containing
    molecules, the headline without the fatty-acyl series, the timsTOF molecules and the tier-1 members (held out of the
    ranker's training)."""
    p = dev_molecules()
    fam = pd.read_csv(ROOT / "results/evaluation/class3-temporal/exp1/describe_panel.csv").set_index("molecule_key")["family"]
    p["family"] = p["molecule_key"].map(fam)
    fatty = p["family"].isin(FATTY).to_numpy()
    ring = (p["scaffold"].fillna("") != "").to_numpy()
    head = p["headline"].to_numpy()
    groups = {"fatty-acyl conjugates": fatty, "not fatty-acyl": ~fatty, "headline, ring-containing": head & ring,
              "headline, not fatty-acyl": head & ~fatty, "headline, ring-containing, not fatty-acyl": head & ring & ~fatty,
              "timstof": p["timstof"].to_numpy(), "tier1 (not ranker-exposed)": p["tier1"].to_numpy()}
    per = pd.read_csv(EXP2 / "per_molecule.csv")
    sg = p["split_group"].to_numpy(object)
    rec = {"note": "post hoc, information: groups chosen after read.json and exp1/describe.json were read; not in the rule", "views": {}}
    for (view, reading), d in per.groupby(["view", "reading"], sort=False):
        d = d.set_index("molecule_key").loc[p["molecule_key"]].reset_index()
        rec["views"].setdefault(view, {})[reading] = {g: summarise(d[m].reset_index(drop=True), sg[m]) for g, m in groups.items() if m.sum()}
    (EXP2 / "posthoc.json").write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stage", choices=["queries", "analogues", "tables", "read", "posthoc", "all"], default="all")
    ap.add_argument("--processes", type=int, default=len(os.sched_getaffinity(0)))
    a = ap.parse_args()
    EXP2.mkdir(parents=True, exist_ok=True)
    if a.stage in ("queries", "all"):
        stage_queries()
    if a.stage in ("analogues", "all"):
        stage_analogues(a.processes)
    if a.stage in ("tables", "all"):
        stage_tables(a.processes)
    if a.stage in ("read", "all"):
        stage_read()
    if a.stage == "posthoc":
        stage_posthoc()


if __name__ == "__main__":
    main()
