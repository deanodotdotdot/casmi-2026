"""The library rule as evidence instead of a hard promotion: the harness (experiment of 17 November 2026).

The ranking stage puts every candidate whose own reference spectra match the query at a mean cosine of 0.7 or more
before every other candidate, by that cosine. This harness reads the default set of weights under the readings' two
library conditions (twins hidden, no reference) and under variants of the rule, from the runs of the reading it is
compared with (`--runs`, read-only), without running the whole stage again for every variant.

  .venv/bin/python -I pipeline/results/isomer_rank/scripts/library_term.py capture DATASET   # library-off scores
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/library_term.py pairs DATASET     # every library cosine
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/library_term.py check DATASET     # the baseline reproduced

`capture` runs the stage with the default set, library off, on the run's candidates and keeps every candidate's score
and library-off rank (the stage writes only the first 100) for the candidates of the first 100 and those with a
reference key. `pairs` computes, with the stage's cosine, every (candidate, query spectrum, reference spectrum) cosine
of the candidates with a reference key, nothing hidden, with the number of matched peaks of each; the hide files of the
two conditions are applied when the cosines are read (`library`). Both write under this checkout's
build/library_term/<dataset>/.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.isomer_rank import REFERENCE_DIR  # noqa: E402
from pipeline.isomer_rank import combiner, stage  # noqa: E402
from pipeline.isomer_rank import score as S  # noqa: E402
from pipeline.isomer_rank.cosine import SLACK, TOL_DA, pair_cosines  # noqa: E402
from pipeline.isomer_rank.reference import Reference  # noqa: E402

RUNS = Path("/home/dean/mass-spec-pubchem-only-share/build/evaluation_runs/branches/pubchem-only-share")
VIEW = "up_to_3_spectra"
SET = "ranker-glacier-fragments-analogues"
MAIN = Path("/home/dean/mass-spec")
STORES = [MAIN / "build/glacier/simulations/MH_35eV", MAIN / "build/simulated_feature/simulations/MH_35eV",
          MAIN / "build/glacier/isomers/simulations/MH_35eV",
          Path("/home/dean/mass-spec-pubchem-only-share/build/glacier/cache/MH_35eV"), MAIN / "build/glacier/cache/MH_35eV"]
OUT = ROOT / "build" / "library_term"
DATASETS = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products", "casmi2022_transfer", "casmi2017")


def label(name: str) -> str:
    return name.replace("-", "_")


GUARD = "gnps_timstof_stress"  # read on its never-seen molecules of folds 0 to 4 only (the protocol's guard): a subset of the run's candidates


def candidates_dir(ds: str) -> Path:
    """The run's isomer-stage output, or for the guard dataset the subset written by `subset` (this checkout's build/)."""
    sub = OUT / ds / "formula_to_isomer"
    return sub if (sub / "record.json").exists() else RUNS / ds / VIEW / "formula_to_isomer"


def subset(ds: str = GUARD) -> None:
    """The isomer stage's output restricted to the dataset's never-seen molecules of folds 0 to 4 (candidates/v1 as
    it is, rows and record unchanged otherwise), so that `pairs` reads only those. `capture` cannot run on it: the
    ranker's cosine cache is of the whole candidate file and refuses a subset. The guard is read without it
    (library_term_guard.py)."""
    pm = pd.read_csv(PER_MOLECULE)
    pm = pm[(pm.dataset == ds) & (pm.view == VIEW)]
    keep = pm[(~pm.trained_on.astype(bool)) & pm.fold.astype(str).str.replace(".0", "", regex=False).isin(list("01234"))].case_id.tolist()
    src, out = RUNS / ds / VIEW / "formula_to_isomer", OUT / ds / "formula_to_isomer"
    out.mkdir(parents=True, exist_ok=True)
    for name in ("candidates.parquet", "molecules.parquet"):
        t = pq.read_table(src / name, filters=[("molecule_id", "in", keep)])
        pq.write_table(t, out / name, compression="zstd")
    import shutil
    shutil.copy(src / "record.json", out / "record.json")
    print(f"[{ds}] {len(keep):,} molecules kept", flush=True)


def stage_rows(candidates: Path):
    """The stage's candidate rows (stage.run's own rule: the first of each (molecule, key)): molecules (sorted ids),
    rows (positions in candidates.parquet), mol, keys."""
    mols = pq.read_table(candidates / "molecules.parquet", columns=["molecule_id"]).to_pandas()
    molecules = sorted(mols.molecule_id)
    t = pq.read_table(candidates / "candidates.parquet", columns=["molecule_id", "key", "formula_rank"])
    mol = pc.index_in(t.column("molecule_id"), value_set=pa.array(molecules, pa.string())).to_numpy().astype(np.int64)
    keys = t.column("key").combine_chunks().cast(pa.string())
    ki = pc.dictionary_encode(keys).indices.to_numpy().astype(np.int64)
    _, first = np.unique(mol * (int(ki.max()) + 1 if len(ki) else 1) + ki, return_index=True)
    rows = np.sort(first)
    return molecules, rows, mol[rows], np.asarray(keys.take(pa.array(rows)).to_pylist(), object), t.column("formula_rank").to_numpy()[rows]


# ------------------------------------------------------------------------------------------------ capture (library off)

def capture(ds: str, processes: int) -> None:
    run = RUNS / ds / VIEW
    rec = json.loads((run / f"isomer_rank_{label(SET)}_nolib" / "record.json").read_text())
    cap = {}
    _combine, _order = combiner.combine, combiner.order

    def combine(cfg, prior, scores, mol, without=None):
        cols, total = _combine(cfg, prior, scores, mol, without)
        cap.update(total=total, mol=mol)
        return cols, total

    def order(cfg, mol, total, formula_rank, library, cutoff, short=None, first=None):
        perm, promoted = _order(cfg, mol, total, formula_rank, library, cutoff, short=short, first=first)
        cap.update(perm=perm, short=short)
        return perm, promoted

    combiner.combine, combiner.order = combine, order
    out = OUT / ds
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    stage.run(candidates_dir(ds), rec["input"]["spectra"], out / "stage_nolib", reference=None, hide=None, weights=SET,
              cosines=rec["input"]["cosines"], threads=1, processes=processes, analogue_reference=REFERENCE_DIR,
              analogue_hide=run / "hide_noref.parquet", structures=None, simulations=[d for d in STORES if d.is_dir()],
              simulation_cache=False, log=lambda s: print(f"[{ds}] {s}", flush=True))
    combiner.combine, combiner.order = _combine, _order
    a = pq.read_table(out / "stage_nolib" / "ranked.parquet", columns=["molecule_id", "rank", "key", "score"]).to_pandas()
    b = pq.read_table(run / f"isomer_rank_{label(SET)}_nolib" / "ranked.parquet", columns=["molecule_id", "rank", "key", "score"]).to_pandas()
    b = b[b.molecule_id.isin(set(a.molecule_id))].reset_index(drop=True)
    same = len(a) == len(b) and (a.molecule_id.values == b.molecule_id.values).all() and (a.key.values == b.key.values).all()
    print(f"[{ds}] the reading's first 100 reproduced: {same}, max |score diff| {np.abs(a.score.values - b.score.values).max() if same else 'n/a'}")
    if not same:
        raise SystemExit("the capture differs from the reading's run")
    molecules, rows, mol, keys, formula_rank = stage_rows(candidates_dir(ds))
    if not np.array_equal(mol, cap["mol"]):
        raise SystemExit("the candidate rows differ from the stage's")
    perm = cap["perm"]
    pm = mol[perm]
    starts = np.searchsorted(pm, np.arange(len(molecules)))
    rank = np.empty(len(mol), np.int64)
    rank[perm] = np.arange(len(perm)) - starts[pm] + 1
    short = np.zeros(len(mol), bool)
    short[cap["short"]] = True
    ref = Reference(REFERENCE_DIR)
    has_key = ref.key_index(pa.array(keys.tolist(), pa.string())) >= 0
    keep = (rank <= 100) | has_key
    names = np.asarray(molecules, object)
    t = pd.DataFrame({"cand": np.flatnonzero(keep).astype(np.int64), "molecule_id": names[mol[keep]], "key": keys[keep],
                      "formula_rank": formula_rank[keep].astype(np.int32), "score": cap["total"][keep], "rank": rank[keep].astype(np.int32),
                      "shortlisted": short[keep], "has_reference_key": has_key[keep]})
    t.to_parquet(out / "candidates_nolib.parquet", index=False)
    import shutil
    shutil.rmtree(out / "stage_nolib")
    print(f"[{ds}] {len(t):,} candidates kept of {len(mol):,} ({int(has_key.sum()):,} with a reference key); {time.time() - t0:.0f} s", flush=True)


# ------------------------------------------------------------------------------------------------- pairs (every cosine)

try:
    from numba import njit, prange
except ImportError:  # pragma: no cover
    raise SystemExit("numba is needed")


@njit(cache=True)
def _cosine_matched(am, ai, bm, bi, tol):
    """cosine._cosine with the number of matched peak pairs: the same arithmetic, in the same order."""
    na, nb = am.shape[0], bm.shape[0]
    if na == 0 or nb == 0:
        return 0.0, 0
    n = 0
    j0 = 0
    for i in range(na):
        while j0 < nb and bm[j0] < am[i] - tol - SLACK:
            j0 += 1
        j = j0
        while j < nb and bm[j] <= am[i] + tol + SLACK:
            if abs(am[i] - bm[j]) <= tol:
                n += 1
            j += 1
    if n == 0:
        return 0.0, 0
    sa = np.sqrt(ai)
    sb = np.sqrt(bi)
    pi = np.empty(n, np.int64)
    pj = np.empty(n, np.int64)
    w = np.empty(n, np.float64)
    k = 0
    j0 = 0
    for i in range(na):
        while j0 < nb and bm[j0] < am[i] - tol - SLACK:
            j0 += 1
        j = j0
        while j < nb and bm[j] <= am[i] + tol + SLACK:
            if abs(am[i] - bm[j]) <= tol:
                pi[k] = i
                pj[k] = j
                w[k] = sa[i] * sb[j]
                k += 1
            j += 1
    order = np.argsort(-w, kind="mergesort")
    used_a = np.zeros(na, np.bool_)
    used_b = np.zeros(nb, np.bool_)
    s = 0.0
    m = 0
    for t in range(n):
        p = order[t]
        if used_a[pi[p]] or used_b[pj[p]]:
            continue
        used_a[pi[p]] = True
        used_b[pj[p]] = True
        s += w[p]
        m += 1
    return s / (np.sqrt(np.sum(sa * sa)) * np.sqrt(np.sum(sb * sb))), m


@njit(parallel=True, cache=True)
def _pair_cosines_matched(q, r, qmz, qit, qoff, rmz, rit, roff, tol):
    out = np.empty(q.shape[0], np.float64)
    cnt = np.empty(q.shape[0], np.int32)
    for p in prange(q.shape[0]):
        a, b = q[p], r[p]
        out[p], cnt[p] = _cosine_matched(qmz[qoff[a]:qoff[a + 1]], qit[qoff[a]:qoff[a + 1]], rmz[roff[b]:roff[b + 1]], rit[roff[b]:roff[b + 1]], tol)
    return out, cnt


def pairs(ds: str) -> None:
    """Every (candidate with a reference key, query spectrum of its molecule, reference spectrum of the candidate under
    the query spectrum's adduct) of the dataset, stage.library_cosines' pairs before any hiding, with the cosine and the
    matched peaks; the hide codes of the two conditions (stage.read_hide)."""
    t0 = time.time()
    run = RUNS / ds / VIEW
    rec = json.loads((run / f"isomer_rank_{label(SET)}_nolib" / "record.json").read_text())
    molecules, rows, mol, keys, _ = stage_rows(candidates_dir(ds))
    spec = stage.read_spectra(stage.resolve(rec["input"]["spectra"]), molecules)
    ref = Reference(REFERENCE_DIR)
    key_index = ref.key_index(pa.array(keys.tolist(), pa.string()))
    cand = np.flatnonzero(key_index >= 0)
    smol = spec["mol"]
    order = np.argsort(smol, kind="stable")
    n_mol = len(molecules)
    per = np.bincount(smol, minlength=n_mol)
    first = np.r_[0, np.cumsum(per)][:-1]
    acode = np.array([ref.adduct_code.get(a, -1) for a in spec["adduct"]], np.int64)
    k = per[mol[cand]]
    item_cand = np.repeat(cand, k)
    item_spec = order[np.repeat(first[mol[cand]], k) + (np.arange(int(k.sum())) - np.repeat(np.cumsum(k) - k, k))]
    start, stop = ref.groups(key_index[item_cand], acode[item_spec])
    has = stop > start
    item_cand, item_spec, start, stop = item_cand[has], item_spec[has], start[has], stop[has]
    m = stop - start
    pair_item = np.repeat(np.arange(len(item_cand)), m)
    pair_ref = np.repeat(start, m) + (np.arange(int(m.sum())) - np.repeat(np.cumsum(m) - m, m))
    args = [np.asarray(item_spec[pair_item], np.int64), np.asarray(pair_ref, np.int64), spec["mz"], spec["it"], spec["off"],
            np.asarray(ref.peak_mz), np.asarray(ref.peak_intensity), np.asarray(ref.spectrum_peak_starts)]
    cos, matched = _pair_cosines_matched(*args, float(TOL_DA))
    check = pair_cosines(*args, TOL_DA)
    if not np.array_equal(cos, check):
        raise SystemExit(f"the cosine with matched peaks differs from the stage's on {int((cos != check).sum())} pairs")
    out = OUT / ds
    out.mkdir(parents=True, exist_ok=True)
    names = np.asarray(molecules, object)
    pd.DataFrame({"cand": item_cand[pair_item].astype(np.int64), "spec": item_spec[pair_item].astype(np.int32), "ref": pair_ref.astype(np.int64),
                  "cos": cos, "matched": matched}).to_parquet(out / "pairs.parquet", index=False)
    pd.DataFrame({"cand": cand, "molecule_id": names[mol[cand]], "key": keys[cand], "mol": mol[cand]}).to_parquet(out / "reference_candidates.parquet", index=False)
    n_peaks = np.diff(spec["off"])
    pd.DataFrame({"spec": np.arange(len(smol)), "mol": smol, "molecule_id": names[smol], "adduct": spec["adduct"], "n_peaks": n_peaks}).to_parquet(
        out / "spectra.parquet", index=False)
    for cond in ("twins", "noref"):
        codes, info = stage.read_hide(run / f"hide_{cond}.parquet", molecules, ref)
        np.save(out / f"hidden_{cond}.npy", codes)
    (out / "pairs.json").write_text(json.dumps({"dataset": ds, "molecules": n_mol, "candidates_with_a_reference_key": int(len(cand)),
                                                "items": int(len(item_cand)), "pairs": int(len(cos)), "reference_n": int(ref.n),
                                                "seconds": round(time.time() - t0, 1)}, indent=1))
    print(f"[{ds}] {len(cand):,} candidates with a reference key, {len(item_cand):,} items, {len(cos):,} pairs; {time.time() - t0:.0f} s", flush=True)


# --------------------------------------------------------------------------------------------- the per-candidate table

CUT = 25
CUTOFF = S.CUTOFF  # 0.7
PER_MOLECULE = ROOT / "pipeline/results/evaluation/readings/pubchem-only-share/per_molecule.csv"
CONDITIONS = ("twins", "noref")


def library(ds: str, cond: str) -> pd.DataFrame:
    """Per candidate with a visible pair under the condition: the library cosine as the stage computes it (lib_mean:
    per query spectrum the best cosine over the visible references under its adduct, then the mean over those
    spectra) and the variants read here: lib_max (the best spectrum), mean_k<k> (a spectrum's best over the references
    with k matched peaks or more, 0 when none has), n_items (query spectra read), n_refs (reference spectra),
    matched (the mean of the best pairs' matched peaks)."""
    d = OUT / ds
    pairs_ = pd.read_parquet(d / "pairs.parquet")
    rc = pd.read_parquet(d / "reference_candidates.parquet")
    refn = json.loads((d / "pairs.json").read_text())["reference_n"]
    mol_of = pd.Series(rc.mol.values, index=rc.cand.values)
    pm = mol_of.reindex(pairs_.cand.values).to_numpy().astype(np.int64)
    hidden = np.load(d / f"hidden_{cond}.npy")
    p = pairs_[~np.isin(pm * refn + pairs_.ref.values, hidden)].copy()
    for k in (3, 5):
        p[f"cos_k{k}"] = np.where(p.matched >= k, p.cos, 0.0)
    p = p.sort_values(["cand", "spec", "cos"], ascending=[True, True, False], kind="stable")
    g = p.groupby(["cand", "spec"], sort=False)
    it = g.agg(best=("cos", "first"), matched=("matched", "first"), n_refs=("cos", "size"), best_k3=("cos_k3", "max"), best_k5=("cos_k5", "max")).reset_index()
    c = it.groupby("cand").agg(lib_mean=("best", "mean"), lib_max=("best", "max"), n_items=("best", "size"), n_refs=("n_refs", "sum"),
                               matched=("matched", "mean"), mean_k3=("best_k3", "mean"), mean_k5=("best_k5", "mean"))
    return c


def answers(ds: str) -> dict:
    from pipeline.evaluation import catalog
    return catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()


def table(ds: str) -> dict:
    """{'molecules': per molecule (molecule_id, fold, trained_on, the reading's places, answer_has_reference), cond:
    per-candidate table under the condition (the library-off candidates of the first 100 and every candidate with a
    reference key: rank, score, the library features, answer)}."""
    d = OUT / ds
    c = pd.read_parquet(d / "candidates_nolib.parquet")
    pmol = pd.read_csv(PER_MOLECULE)
    pmol = pmol[(pmol.dataset == ds) & (pmol.view == VIEW)].rename(columns={"case_id": "molecule_id"}).reset_index(drop=True)
    if candidates_dir(ds) != RUNS / ds / VIEW / "formula_to_isomer":  # the guard's subset
        sub = set(pq.read_table(candidates_dir(ds) / "molecules.parquet", columns=["molecule_id"]).column("molecule_id").to_pylist())
        pmol = pmol[pmol.molecule_id.isin(sub)].reset_index(drop=True)
    acc = answers(ds)
    c["answer"] = [k in acc.get(m, ()) for m, k in zip(c.molecule_id.values, c.key.values)]
    code = {m: i for i, m in enumerate(pmol.molecule_id)}
    c = c[c.molecule_id.isin(code)].copy()
    c["m"] = c.molecule_id.map(code).astype(np.int64)
    out = {"molecules": pmol}
    for cond in CONDITIONS:
        t = c.join(library(ds, cond), on="cand")
        out[cond] = t.sort_values(["m", "rank"], kind="stable").reset_index(drop=True)
    has = out["twins"][out["twins"].answer & out["twins"].lib_mean.notna()].m.unique()
    pmol["answer_has_reference"] = np.isin(np.arange(len(pmol)), has)
    return out


def places(t: pd.DataFrame, n_mol: int, promoted: np.ndarray, pkey: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Each molecule's answer place (inf when not among the rows): promoted rows first by pkey descending, then every
    row by s descending; ties by the library-off rank."""
    m = t.m.to_numpy()
    o = np.lexsort((t["rank"].to_numpy(), -s, -np.where(promoted, pkey, 0.0), ~promoted, m))
    sm = m[o]
    starts = np.searchsorted(sm, np.arange(n_mol))
    pos = np.empty(len(m), np.int64)
    pos[o] = np.arange(len(o)) - starts[sm] + 1
    ans = t.answer.to_numpy()
    pl = np.full(n_mol, np.inf)
    np.minimum.at(pl, m[ans], pos[ans].astype(float))
    return pl


def rr(pl: np.ndarray) -> np.ndarray:
    return np.where(pl <= CUT, 1.0 / pl, 0.0)


def baseline(t: pd.DataFrame) -> tuple:
    lib = t.lib_mean.to_numpy()
    prom = np.nan_to_num(lib, nan=-np.inf) >= CUTOFF
    return prom, lib, t.score.to_numpy()


def check(ds: str) -> dict:
    """The default set under the two conditions reproduced from the parts: the answer's place against the reading's."""
    tb = table(ds)
    pm = tb["molecules"]
    res = {}
    for cond in CONDITIONS:
        t = tb[cond]
        pl = places(t, len(pm), *baseline(t))
        ref = pm[f"place_{label(SET)}_{cond}"].fillna(np.inf).to_numpy()
        a, b = np.minimum(pl, 101), np.minimum(ref, 101)
        res[cond] = {"molecules": int(len(pm)), "same_place": int((a == b).sum()), "mrr_here": round(float(rr(pl).mean()), 4),
                     "mrr_reading": round(float(rr(ref).mean()), 4)}
    pl = places(tb["twins"], len(pm), np.zeros(len(tb["twins"]), bool), np.zeros(len(tb["twins"])), tb["twins"].score.to_numpy())
    ref = pm[f"place_{label(SET)}_nolib"].fillna(np.inf).to_numpy()
    res["nolib"] = {"same_place": int((np.minimum(pl, 101) == np.minimum(ref, 101)).sum()), "mrr_here": round(float(rr(pl).mean()), 4),
                    "mrr_reading": round(float(rr(ref).mean()), 4)}
    print(ds, json.dumps(res))
    return res


# ------------------------------------------------------------------------------------------------- the new set of weights

GATED_SET = "ranker-glacier-fragments-analogues-library-gate"
GATED_RULE = {"spectrum": "best", "cutoff": 0.8, "within": 4.0}  # the variant chosen on the development folds (library_term.md)


def write_set() -> Path:
    """weight_sets/<GATED_SET>.json: the default set's block as its file holds it, every number read from it, and the
    library rule chosen on the development folds; the default set and _stage.json untouched."""
    from pipeline.isomer_rank import weights
    sets = ROOT / "pipeline" / "isomer_rank" / "weight_sets"
    base = json.loads((sets / f"{SET}.json").read_text())
    if base.get("library_rule") is not None:
        raise SystemExit(f"{SET} already names a library rule")
    block = {**{k: v for k, v in base.items() if k != "provenance"}, "library_rule": dict(GATED_RULE),
             "provenance": {"of_the_weights": f"those of {SET}, copied from its file unchanged (its provenance: {SET}'s)",
                            "library_rule": "chosen on the development folds 0 to 4 (Enveda natural products, Public natural products never seen) by the rule "
                                            "written before the external check: pipeline/results/isomer_rank/library_term.md, written by "
                                            "pipeline/results/isomer_rank/scripts/library_term.py write-set, 17 November 2026"}}
    out = weights.set_file(GATED_SET, sets)
    out.write_text(json.dumps(block, indent=1) + "\n")
    print(f"wrote {out}")
    return out


def gated(t: pd.DataFrame, rule: dict = GATED_RULE) -> tuple:
    """The chosen variant on a per-candidate table: promoted when the library cosine the rule names (lib_max: the
    best spectrum's) is the cutoff or more and the library-off score is within the margin of the molecule's best."""
    x = t["lib_max" if rule["spectrum"] == "best" else "lib_mean"].to_numpy()
    s = t.score.to_numpy()
    top = t.groupby("m").score.transform("max").to_numpy()
    prom = (np.nan_to_num(x, nan=-np.inf) >= rule["cutoff"]) & (s >= top - rule["within"])
    return prom, np.nan_to_num(x, nan=0.0), s


def end_to_end(ds: str, processes: int) -> dict:
    """The stage itself with GATED_SET under each condition (the reference file and the condition's hide file), and the
    answer's place in its ranked.parquet against this harness's."""
    from pipeline.isomer_rank import weights
    importlib_reload_weights()
    run = RUNS / ds / VIEW
    rec = json.loads((run / f"isomer_rank_{label(SET)}_nolib" / "record.json").read_text())
    tb = table(ds)
    pm = tb["molecules"]
    acc = answers(ds)
    res = {}
    for cond in CONDITIONS:
        out = OUT / ds / f"stage_gated_{cond}"
        t0 = time.time()
        stage.run(run / "formula_to_isomer", rec["input"]["spectra"], out, reference=REFERENCE_DIR, hide=run / f"hide_{cond}.parquet", weights=GATED_SET,
                  cosines=rec["input"]["cosines"], threads=1, processes=processes, analogue_reference=REFERENCE_DIR,
                  analogue_hide=run / "hide_noref.parquet", structures=None, simulations=[d for d in STORES if d.is_dir()],
                  simulation_cache=False, log=lambda s: print(f"[{ds} {cond}] {s}", flush=True))
        r = pq.read_table(out / "ranked.parquet", columns=["molecule_id", "rank", "key", "promoted"]).to_pandas()
        r["answer"] = [k in acc.get(m, ()) for m, k in zip(r.molecule_id.values, r.key.values)]
        stage_place = r[r.answer].groupby("molecule_id")["rank"].min().reindex(pm.molecule_id).fillna(np.inf).to_numpy()
        here = places(tb[cond], len(pm), *gated(tb[cond]))
        a, b = np.minimum(stage_place, 101), np.minimum(here, 101)
        res[cond] = {"molecules": int(len(pm)), "same_place": int((a == b).sum()), "mrr_stage": round(float(rr(stage_place).mean()), 4),
                     "mrr_harness": round(float(rr(here).mean()), 4), "promoted_rows": int(r.promoted.sum()), "seconds": round(time.time() - t0, 1)}
        print(ds, cond, json.dumps(res[cond]), flush=True)
    (OUT / ds / "end_to_end.json").write_text(json.dumps(res, indent=1))
    return res


def importlib_reload_weights() -> None:
    """The set file is written by write-set; the combiner reads weights.COMBINER at import."""
    from pipeline.isomer_rank import weights
    if GATED_SET not in weights.COMBINER:
        raise SystemExit(f"{GATED_SET} is not a shipped set: run write-set first")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=("subset", "capture", "pairs", "check", "write-set", "end-to-end"))
    ap.add_argument("datasets", nargs="*", default=list(DATASETS))
    ap.add_argument("--processes", type=int, default=4)
    a = ap.parse_args()
    if a.what == "write-set":
        write_set()
        return
    for ds in a.datasets:
        {"subset": lambda: subset(ds), "capture": lambda: capture(ds, a.processes), "pairs": lambda: pairs(ds), "check": lambda: check(ds),
         "end-to-end": lambda: end_to_end(ds, a.processes)}[a.what]()


if __name__ == "__main__":
    main()
