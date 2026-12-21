"""The failure study, part `models`: one row per molecule of the three datasets, from capture.py's per-candidate tables.

For each molecule: the answer's place and outcome; the first-placed candidate (the winner); the answer's place among its
same-formula isomers by each spectral model (the mean of the three checkpoints' cosines, each checkpoint alone, GLACIER's
cosine, the full score); GLACIER's cosine of the answer and of the winner. GLACIER's cosine of an answer outside the
shortlist (the stage computes the term for the first 100 only) is computed here with the stage's own function: the
simulation is read from the saved run's stores, or simulated and appended to this checkout's cache.

Two sets of isomers:
- `short`: the shortlisted candidates of the answer's formula, with the answer added when it is not shortlisted (the set
  on which GLACIER's term exists; the earlier analysis's "about 95 same-formula isomers in the shortlist");
- `all`: every candidate of the answer's formula (the ranker's cosine exists for all of them).

A place among isomers is 1 + the number of other isomers with a higher value; the percentile is (the number higher + half
the number tied) / the number of other isomers (0: the answer is best; 0.5: a random order; empty with no other isomer).

  OMP_NUM_THREADS=1 .venv/bin/python -I pipeline/results/failure_study/scripts/molecules.py

Writes build/failure_study/models/molecules.parquet and the candidate rows of the isomer sets (isomers.parquet).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.evaluation import catalog  # noqa: E402
from pipeline.isomer_rank import simulated  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from capture import RUNS, OUT, absolute  # noqa: E402

DATASETS = ("casmi2022_transfer", "casmi2017", "enveda_natural_products")
PM = ROOT / "pipeline/results/evaluation/readings/exp-combined/per_molecule.csv"
MODELS = {"ranker": "raw_cosine", "sim67": "cos_sim67", "sim50": "cos_sim50", "final30": "cos_final30", "glacier": "raw_glacier", "score": "score"}
GLACIER_SHA = None


def outcome(r):
    if not np.isfinite(r):
        return "not a candidate"
    r = int(r)
    return ("answer first" if r == 1 else "places 2 to 5" if r <= 5 else "places 6 to 25" if r <= 25
            else "in the first 100, beyond 25" if r <= 100 else "outside the first 100")


OUTCOMES = ["answer first", "places 2 to 5", "places 6 to 25", "in the first 100, beyond 25", "outside the first 100", "not a candidate"]


def place_pct(values: np.ndarray, i: int) -> tuple[float, float, int]:
    """The place and percentile of row i among `values` (NaN values are left out; NaN when row i has none)."""
    v = values[i]
    ok = np.isfinite(values)
    if not np.isfinite(v):
        return np.nan, np.nan, int(ok.sum())
    others = ok.copy()
    others[i] = False
    n = int(others.sum())
    hi = int((values[others] > v).sum())
    tie = int((values[others] == v).sum())
    return 1.0 + hi, (hi + 0.5 * tie) / n if n else np.nan, n + 1


def strata(ds: str, pm: pd.DataFrame) -> pd.Series:
    x = pm[pm.dataset == ds].set_index("case_id")
    never = ~x.trained_on & x.reachable & (x.n_target_references_surviving.fillna(0) == 0)
    if ds == "casmi2022_transfer":
        return pd.Series(np.where(never & ~x.pubchem_only, "never seen, no reference, annotated answer",
                                  np.where(never & x.pubchem_only, "never seen, no reference, PubChem-only answer", "the other molecules")), index=x.index)
    if ds == "casmi2017":
        return pd.Series(np.where(~x.trained_on, "the ranker never saw", "the ranker trained on"), index=x.index)
    return pd.Series("all", index=x.index)


def glacier_of(ds: str, rows: pd.DataFrame, mids: list, modes: bool = False):
    """GLACIER's cosine (the stage's term before its weight) of the given candidate rows (molecule_id, smiles); with
    `modes`, also the mean over the molecule's [M+H]+-family spectra alone and over its negative-family spectra alone."""
    rec = json.loads((RUNS[ds] / "record.json").read_text())
    inp, sims = rec["input"], rec["input"]["simulations"]
    stores = [absolute(d) for d in list(sims["stores"]) + [sims["cache"]] if absolute(d).is_dir()]
    cache = simulated.CACHE  # this checkout's
    stores = [cache] + stores if cache.is_dir() else stores
    sha = rec["config"]["simulated"]["glacier_sha256"]
    spectra, _ = simulated.query_spectra(absolute(inp["spectra"]), mids)
    pos = {m: i for i, m in enumerate(mids)}
    need = set(rows.smiles)
    held = simulated.store_lookup(stores, need, glacier_sha256=sha)
    missing = sorted(need - set(held))
    made = {}
    if missing:
        from pipeline.glacier import CHECKPOINT
        cache.mkdir(parents=True, exist_ok=True)
        made, counts = simulated.simulate_missing(missing, CHECKPOINT, sha, processes=1, threads=4, log=print, cache=simulated.usable_cache(cache),
                                                  keys=dict(zip(rows.smiles, rows.key)))
        print(f"[{ds}] simulated {len(missing)} structures: {counts}", flush=True)
    sims_ = {**held, **made}
    out, pos_, neg_ = np.full(len(rows), np.nan), np.full(len(rows), np.nan), np.full(len(rows), np.nan)
    for j, (m, s) in enumerate(zip(rows.molecule_id, rows.smiles)):
        sp = spectra.get(pos[m])
        if sp is None:
            continue
        mz, it = sims_.get(s, (np.zeros(0), np.zeros(0)))
        out[j] = simulated.candidate_cosine(sp, mz, it) if len(mz) else 0.0
        for target, part in ((pos_, [x for x in sp if x[3] == 0.0]), (neg_, [x for x in sp if x[3] != 0.0])):
            if part:
                target[j] = simulated.candidate_cosine(part, mz, it) if len(mz) else 0.0
    return (out, pos_, neg_) if modes else out


def one(ds: str, pm: pd.DataFrame):
    t = pd.read_parquet(OUT / f"{ds}_all.parquet")
    sm = pd.read_parquet(OUT / f"{ds}_smiles.parquet")
    if not (sm.key.values == t.key.values).all():
        raise SystemExit("the SMILES table is not in the candidates' order")
    t["smiles"] = sm.smiles.values
    del sm
    run = RUNS[ds]
    mids = sorted(pq.read_table(run / "molecules.parquet", columns=["molecule_id"]).column("molecule_id").to_pylist())
    saved = pq.read_table(run / "ranked.parquet", columns=["molecule_id", "rank", "key"]).to_pandas()
    ans = catalog.answers(ds).set_index("case_id")
    pop = catalog.population(ds).set_index("case_id")
    st = strata(ds, pm)
    t["is_answer"] = t.key.values == ans.metric_key.reindex(t.molecule_id.values).values
    # GLACIER's cosine of the answers outside the shortlist
    a_out = t[t.is_answer & ~t.shortlisted][["molecule_id", "key", "smiles"]]
    g_extra = glacier_of(ds, a_out, mids) if len(a_out) else np.zeros(0)
    t["glacier_cos"] = t.raw_glacier
    t.loc[a_out.index, "glacier_cos"] = g_extra
    rows, iso = [], []
    by = dict(tuple(t.groupby("molecule_id", sort=False)))
    for m in mids:
        g = by.get(m)
        r = {"dataset": ds, "molecule_id": m, "stratum": st.get(m, "not in the readings"),
             "adducts": pop.query_adducts_reported.get(m), "instruments": pop.query_instrument_classes.get(m),
             "energy_known": pop.query_energy_available.get(m), "answer_smiles": ans.answer_smiles.get(m), "answer_key": ans.metric_key.get(m),
             "answer_formula": ans.formula.get(m), "answer_mass": ans.exact_mass.get(m), "pubchem_only": pop.pubchem_only.get(m),
             "in_massspecgym": pop.in_massspecgym_any_split.get(m), "n_candidates": 0 if g is None else len(g)}
        if g is None or not g.is_answer.any():
            r.update(place=np.nan, outcome="not a candidate")
            rows.append(r)
            continue
        a = g[g.is_answer].iloc[0]
        w = g.loc[g["rank"].idxmin()]
        same = g[g.formula_key == a.formula_key]
        short = same[same.shortlisted | same.is_answer]
        r.update(place=int(a["rank"]), outcome=outcome(a["rank"]), answer_shortlisted=bool(a.shortlisted), answer_shortlist_place=int(a.ranker_rank),
                 answer_formula_rank=int(a.formula_rank), answer_annotated=bool(a.annotated), answer_np=a.np_value,
                 n_isomers_all=len(same), n_isomers_short=len(short),
                 winner_key=w.key, winner_smiles=w.smiles, winner_same_formula=bool(w.formula_key == a.formula_key), winner_annotated=bool(w.annotated),
                 winner_is_answer=bool(w.is_answer))
        for name, col in MODELS.items():
            v = "glacier_cos" if name == "glacier" else col
            ia = list(short.index).index(a.name)
            p, q, n = place_pct(short[v].to_numpy(float), ia)
            r[f"{name}_place_short"], r[f"{name}_pct_short"] = p, q
            if name != "glacier":
                p, q, n = place_pct(same[v].to_numpy(float), list(same.index).index(a.name))
                r[f"{name}_place_all"], r[f"{name}_pct_all"] = p, q
            r[f"answer_{name}"] = float(a[v])
            r[f"winner_{name}"] = float(w["glacier_cos" if name == "glacier" else col])
        r["answer_glacier_pct_all_short"] = r["glacier_pct_short"]
        rows.append(r)
        s = short[["molecule_id", "key", "smiles", "is_answer", "rank", "annotated", "raw_cosine", "cos_sim67", "cos_sim50", "cos_final30",
                   "glacier_cos", "score", "shortlisted"]].copy()
        s["dataset"] = ds
        s["is_winner"] = s.key == w.key
        iso.append(s)
    d = pd.DataFrame(rows)
    # GLACIER's cosine of the answer and of the winner on the [M+H]+-family spectra alone and on the negative-family ones alone
    for who in ("answer", "winner"):
        k = d[f"{who}_key" if who == "winner" else "answer_key"]
        sel = t.merge(pd.DataFrame({"molecule_id": d.molecule_id, "key": k}).dropna(), on=["molecule_id", "key"])[["molecule_id", "key", "smiles"]]
        sel = sel[sel.molecule_id.isin(set(d.molecule_id[d.place.notna()]))]
        allc, pc, nc = glacier_of(ds, sel, mids, modes=True)
        m = pd.DataFrame({"molecule_id": sel.molecule_id.values, f"{who}_glacier_check": allc, f"{who}_glacier_pos": pc, f"{who}_glacier_neg": nc})
        d = d.merge(m, on="molecule_id", how="left")
    bad = (np.abs(d.answer_glacier_check - d.answer_glacier) > 1e-9).sum() + (np.abs(d.winner_glacier_check - d.winner_glacier) > 1e-9).sum()
    print(f"[{ds}] GLACIER's cosine recomputed for the answers and winners: {bad} differ from the stage's", flush=True)
    # the places must equal the saved run's
    sv = saved.merge(ans.metric_key.rename("answer_key"), left_on="molecule_id", right_index=True)
    sv = sv[sv.key == sv.answer_key].set_index("molecule_id")["rank"]
    mine = d.set_index("molecule_id").place
    ok = mine[mine <= 100].astype(int).equals(sv.reindex(mine[mine <= 100].index).astype(int)) and set(sv.index) == set(mine[mine <= 100].index)
    print(f"[{ds}] {len(d)} molecules; the answer's place within the first 100 equals the saved run's for every molecule: {ok}", flush=True)
    if not ok:
        raise SystemExit("places differ from the saved run")
    return d, pd.concat(iso, ignore_index=True)


def main():
    pm = pd.read_csv(PM)
    pm = pm[pm.view == "up_to_3_spectra"]
    ds_, iso_ = [], []
    for ds in DATASETS:
        d, iso = one(ds, pm)
        ds_.append(d)
        iso_.append(iso)
    d = pd.concat(ds_, ignore_index=True)
    d.to_parquet(OUT / "molecules.parquet", index=False)
    pd.concat(iso_, ignore_index=True).to_parquet(OUT / "isomers.parquet", index=False)
    print(d.groupby(["dataset", "outcome"]).size().unstack(fill_value=0)[[o for o in OUTCOMES if o in set(d.outcome)]])


if __name__ == "__main__":
    main()
