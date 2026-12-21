"""A structural-consensus term for the ranking stage, read from the default set's existing runs (17 November 2026).

The ranking stage scores each candidate on its own. The consensus term gives each of a molecule's first 100 candidates
(by the default set's score, library off) the probability-weighted structural similarity to the others:

    consensus(i) = sum over j != i of p_j * sim(i, j)^k        (or the maximum over j != i, variant "max")
    p            = softmax(s / T) over the molecule's first 100, s the default set's score (variant "full") or the score
                   without the prior (variant "evidence": the formula fit, the ranker's cosine, GLACIER's cosine, the
                   fragment, loss and analogue terms)
    sim          the Tanimoto of count fingerprints: Morgan radius 2 (2,048 bits) or Morgan radius 1 (2,048 bits)
    scope        every other candidate of the 100 ("across") or only those of the candidate's formula ("same")

and the new score is the default set's score + w * consensus. The harness reads the default set's library-off run of
each evaluation dataset (its ranked.parquet: each molecule's best 100 with every term), re-orders the 100 by the new
score (ties by the old order), and assembles the library conditions as pipeline_readings.py does (formula-only's
promoted candidates of the condition first). With w = 0 it reproduces the reading's places molecule by molecule.

  .venv/bin/python -I pipeline/results/isomer_rank/scripts/consensus_term.py sims [--processes 5]
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/consensus_term.py development
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/consensus_term.py external
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/consensus_term.py page

sims         the fingerprint similarities of every molecule's 100 candidates (build/isomer_rank/consensus/, this checkout)
development  every variant on the development folds (0 to 4) of Enveda natural products, TIMS Bench plant standards and
             the never-seen molecules of Public natural products; w by a one-dimensional search of MRR@25 under the
             "no reference" condition, pooled over those molecules, cross-fitted by fold; the variant chosen
external     once: the chosen variant and its w on CASMI 2022 transfer and CASMI 2017, board-like
page         the page from the record

Writes pipeline/results/isomer_rank/consensus_term.json and consensus_term.md.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.results.isomer_rank.scripts.evaluation_refit import paired  # noqa: E402

TREE = Path(os.environ.get("CONSENSUS_TREE", "/home/dean/mass-spec-pubchem-only-share/build/evaluation_runs/branches/pubchem-only-share"))
VIEW = "up_to_3_spectra"
BASE = "ranker_glacier_fragments_analogues"
DEV = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products")
EXTERNAL = ("casmi2022_transfer", "casmi2017")
STRESS = "gnps_timstof_stress"  # read once after the external check, as a diagnosis of the PubChem-only answers only
SIMS = ROOT / "build" / "isomer_rank" / "consensus"
RECORD = ROOT / "pipeline" / "results" / "isomer_rank" / "consensus_term.json"
PAGE = ROOT / "pipeline" / "results" / "isomer_rank" / "consensus_term.md"
FPS = ("morgan2", "morgan1")
CUT = 25
WS = (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0, 48.0, 64.0, 96.0)
CONDS = ("nolib", "twins", "noref")


def log(m: str) -> None:
    print(time.strftime("%H:%M:%S"), m, flush=True)


# --------------------------------------------------------------------------------------------- the fingerprints

def fingerprints(smiles: list[str]) -> dict:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator as G
    RDLogger.DisableLog("rdApp.*")
    gens = {"morgan2": G.GetMorganGenerator(radius=2, fpSize=2048), "morgan1": G.GetMorganGenerator(radius=1, fpSize=2048)}
    out = {k: np.zeros((len(smiles), 2048), np.uint16) for k in gens}
    ok = np.zeros(len(smiles), bool)
    for i, s in enumerate(smiles):
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        ok[i] = True
        for k, g in gens.items():
            out[k][i] = g.GetCountFingerprintAsNumPy(m)
    return out, ok


def count_tanimoto(X: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """sum(min) / sum(max) of every pair of rows of X (counts); 0 for a row RDKit could not read."""
    X = X.astype(np.int32)
    mn = np.minimum(X[:, None, :], X[None, :, :]).sum(-1).astype(np.float64)
    tot = X.sum(1).astype(np.float64)
    mx = tot[:, None] + tot[None, :] - mn
    S = np.where(mx > 0, mn / np.where(mx > 0, mx, 1), 0.0)
    S[~ok] = 0.0
    S[:, ~ok] = 0.0
    return S.astype(np.float32)


def molecule_sims(smiles: list[str]) -> dict:
    fp, ok = fingerprints(smiles)
    return {k: count_tanimoto(fp[k], ok) for k in FPS}


def _work(item):
    m, smiles = item
    return m, molecule_sims(smiles)


def ranked(ds: str) -> pd.DataFrame:
    run = TREE / ds / VIEW / f"isomer_rank_{BASE}_nolib"
    rec = json.loads((run / "record.json").read_text())
    c = rec["config"]
    assert c["weights_set"] == "ranker-glacier-fragments-analogues" and abs(c["q"] - 1 / 3) < 1e-12 and not c.get("annotated_first", False), run
    assert rec["input"].get("reference") is None, f"{run}: not library off"
    r = pq.read_table(run / "ranked.parquet", columns=["molecule_id", "rank", "key", "smiles", "formula_key", "formula_rank", "score", "prior", "promoted"]).to_pandas()
    assert not r.promoted.any()
    return r.sort_values(["molecule_id", "rank"], kind="stable").reset_index(drop=True)


def cmd_sims(a) -> None:
    from multiprocessing import Pool
    SIMS.mkdir(parents=True, exist_ok=True)
    for ds in a.datasets:
        out = SIMS / f"{ds}.npz"
        if out.exists():
            log(f"{ds}: {out} exists")
            continue
        r = ranked(ds)
        if ds in ("public_natural_products", STRESS):  # the never-seen molecules only (the reading reads no other)
            d = molecules(ds)
            r = r[r.molecule_id.isin(set(d.index[~d.trained_on]))]
        items = [(m, g.smiles.tolist()) for m, g in r.groupby("molecule_id", sort=True)]
        t0 = time.time()
        with Pool(a.processes) as p:
            res = dict(p.imap_unordered(_work, items, chunksize=4))
        arrays = {}
        for m, _ in items:
            for k in FPS:
                arrays[f"{m}|{k}"] = res[m][k]
        np.savez(out, **arrays)
        log(f"{ds}: {len(items)} molecules, {len(r):,} candidates, {time.time() - t0:.0f} s")


# ------------------------------------------------------------------------------------------------- the molecules

def molecules(ds: str) -> pd.DataFrame:
    d = pd.read_parquet(TREE / ds / VIEW / "per_molecule.parquet")
    d["trained_on"] = d.in_cleaned_reference.astype(bool) & ~d.in_legacy_tier1.astype(bool) & ~d.in_legacy_tier2.astype(bool)
    d["reachable"] = d.structure_availability.eq("independently_available")
    d["no_reference_left"] = d.n_target_references_surviving.fillna(0).eq(0)
    d["klass"] = np.where(d.pubchem_only.isna(), "unknown", np.where(d.pubchem_only.fillna(False).astype(bool), "pubchem_only", "annotated"))
    d["fold"] = d.fold.astype(str)
    return d


def promoted(ds: str, cond: str) -> dict:
    r = pq.read_table(TREE / ds / VIEW / f"isomer_rank_formula_only_{cond}" / "ranked.parquet", columns=["molecule_id", "rank", "key", "promoted"]).to_pandas()
    r = r[r.promoted].sort_values(["molecule_id", "rank"])
    return {m: g.key.tolist() for m, g in r.groupby("molecule_id", sort=False)}


class Molecule:
    """One molecule's 100 candidates with what the places need."""

    def __init__(self, mid, g: pd.DataFrame, acc: set, prom: dict, sims: dict | None):
        self.id = mid
        self.score = g.score.to_numpy(np.float64)
        self.prior = g.prior.to_numpy(np.float64)
        self.fk = g.formula_key.to_numpy()
        self.n = len(g)
        keys = g.key.to_numpy(object)
        self.acc = np.array([k in acc for k in keys], bool)
        self.prom = {}
        for c in ("twins", "noref"):
            first = prom[c].get(mid, [])
            pa_ = next((i + 1 for i, k in enumerate(first) if k in acc), None)
            self.prom[c] = (len(first), pa_, np.array([k in set(first) for k in keys], bool))
        self.sims = sims
        self.same = self.fk[:, None] == self.fk[None, :]

    def places(self, new: np.ndarray) -> dict:
        """The answer's place under each condition with the score `new` (ties by the old order)."""
        out = {}
        idx = np.arange(self.n)
        for cond in CONDS:
            if cond == "nolib":
                P, pa_, mask = 0, None, np.zeros(self.n, bool)
            else:
                P, pa_, mask = self.prom[cond]
            if pa_ is not None:
                out[cond] = float(pa_)
                continue
            cand = np.flatnonzero(self.acc & ~mask)
            if len(cand) == 0:
                out[cond] = np.nan
                continue
            keep = ~mask
            best = np.inf
            for a in cand:
                ahead = keep & ((new > new[a]) | ((new == new[a]) & (idx < a)))
                best = min(best, int(ahead.sum()))
            out[cond] = float(P + 1 + best)
        return out


def load(ds: str, only=None) -> tuple[pd.DataFrame, list]:
    from pipeline.evaluation import catalog
    d = molecules(ds)
    acc = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()
    prom = {c: promoted(ds, c) for c in ("twins", "noref")}
    r = ranked(ds)
    z = np.load(SIMS / f"{ds}.npz")
    have = {k.split("|")[0] for k in z.files}
    mols = []
    for m, g in r.groupby("molecule_id", sort=True):
        if m not in have or (only is not None and m not in only):
            continue
        mols.append(Molecule(m, g, acc.get(m, set()), prom, {k: z[f"{m}|{k}"].astype(np.float64) for k in FPS}))
    seen = set(r.molecule_id)
    for m in d.index:  # a molecule of the population without a candidate (the isomer stage's fallback) counts, at 0
        if m not in seen and (only is None or m in only):
            assert all(m not in prom[c] for c in prom), m
            mols.append(Empty(m))
    return d, mols


class Empty:
    """A molecule without a candidate: no place in any condition, whatever the term."""

    def __init__(self, mid):
        self.id = mid
        self.score = np.zeros(0)

    def places(self, new) -> dict:
        return {c: np.nan for c in CONDS}


# ------------------------------------------------------------------------------------------------- the variants

BASE_VARIANT = {"p": "full", "T": 1.0, "agg": "sum", "scope": "across", "k": 1, "fp": "morgan2", "self": False}
ONE_AT_A_TIME = [("a: p from the full score (base)", {}),
                 ("a, T 3", {"T": 3.0}), ("a, T 10", {"T": 10.0}),
                 ("a, T 30", {"T": 30.0}), ("a, T infinite (p uniform)", {"T": float("inf")}),
                 ("b: p from the evidence only", {"p": "evidence"}), ("b, T 3", {"p": "evidence", "T": 3.0}),
                 ("b, T 10", {"p": "evidence", "T": 10.0}), ("b, T 30", {"p": "evidence", "T": 30.0}),
                 ("c: the maximum", {"agg": "max"}),
                 ("d: same formula only", {"scope": "same"}),
                 ("e: kernel k 3", {"k": 3}),
                 ("Morgan radius 1", {"fp": "morgan1"}),
                 ("with the candidate itself (j = i)", {"self": True})]


def name_of(v: dict) -> str:
    return "|".join(f"{k}={v[k]}" for k in BASE_VARIANT)


def consensus(m: Molecule, v: dict) -> np.ndarray:
    s = m.score if v["p"] == "full" else m.score - m.prior
    z = s / v["T"] if np.isfinite(v["T"]) else np.zeros_like(s)
    p = np.exp(z - z.max())
    p /= p.sum()
    S = m.sims[v["fp"]] ** v["k"]
    K = S * p[None, :]
    if not v["self"]:
        K = K.copy()
        np.fill_diagonal(K, 0.0)
    if v["scope"] == "same":
        K = np.where(m.same, K, 0.0)
    return K.max(1) if v["agg"] == "max" else K.sum(1)


def rr(place: float) -> float:
    return 0.0 if not (place <= CUT) else 1.0 / place


def table(mols: list, d: pd.DataFrame, v: dict, ws=WS) -> pd.DataFrame:
    """Reciprocal ranks (library conditions) of every molecule at every w: rows (molecule, w)."""
    rows = []
    for m in mols:
        c = consensus(m, v) if isinstance(m, Molecule) else np.zeros(0)
        reach = bool(d.at[m.id, "reachable"])
        for w in ws:
            pl = m.places(m.score + w * c)
            rows.append((m.id, w, *[rr(pl[x]) if (reach or x == "nolib") else 0.0 for x in CONDS], pl["nolib"]))
    return pd.DataFrame(rows, columns=["molecule_id", "w", *CONDS, "place_nolib"])


def check_reproduction(d: pd.DataFrame, mols: list) -> dict:
    diff = 0
    for m in mols:
        if not isinstance(m, Molecule):
            continue
        pl = m.places(m.score)
        for c in CONDS:
            ref = d.at[m.id, f"place_{BASE}_{c}"]
            mine = pl[c]
            if not ((np.isnan(mine) and (pd.isna(ref) or ref > 100)) or mine == ref):
                diff += 1
    return {"molecules": len(mols), "places_that_differ": diff}


def dev_population() -> tuple[dict, dict]:
    """The development molecules: folds 0 to 4 of the three datasets, Public natural products' never-seen only."""
    data, checks = {}, {}
    for ds in DEV:
        d = molecules(ds)
        sel = d.fold.isin(["0", "1", "2", "3", "4"])
        if ds == "public_natural_products":
            sel &= ~d.trained_on
        d, mols = load(ds, only=set(d.index[sel]))
        checks[ds] = check_reproduction(d, mols)
        data[ds] = (d, mols)
        log(f"{ds}: {len(mols)} molecules, reproduction {checks[ds]}")
    return data, checks


def cmd_development(a) -> None:
    data, checks = dev_population()
    variants = [(lab, {**BASE_VARIANT, **ch}) for lab, ch in ONE_AT_A_TIME]
    if a.grid:
        grid = [dict(zip(BASE_VARIANT, vals)) for vals in itertools.product(["full", "evidence"], [1.0, 3.0, 10.0, 30.0, float("inf")], ["sum"], ["across", "same"], [1, 3],
                                                                            ["morgan2", "morgan1"], [False, True])]
        have = {name_of(v) for _, v in variants}
        variants += [(name_of(v), v) for v in grid if name_of(v) not in have]
    rec = {"tree": str(TREE), "view": VIEW, "reproduction": checks, "ws": list(WS), "variants": {}}
    if RECORD.exists():  # the choice and the external check, once made, are kept
        old = json.loads(RECORD.read_text())
        rec.update({k: old[k] for k in ("chosen", "external", "stress_diagnosis") if k in old})
    per_mol = {}
    for lab, v in variants:
        t0 = time.time()
        frames = []
        for ds, (d, mols) in data.items():
            t = table(mols, d, v)
            t["dataset"] = ds
            t["fold"] = d.fold.reindex(t.molecule_id).to_numpy()
            frames.append(t)
        t = pd.concat(frames, ignore_index=True)
        res = summarise(t)
        res["variant"] = v
        if lab not in dict(ONE_AT_A_TIME):  # the grid's variants: the pooled readings only
            res = {k: res[k] for k in ("variant", "w_pooled", "w_by_fold", "pooled_noref_at_w")} | {"cross_fitted": {"pooled": res["cross_fitted"]["pooled"]}}
        rec["variants"][lab] = res
        per_mol[lab] = t
        log(f"{lab}: w* {res['w_pooled']} pooled noref {res['pooled_noref_at_w'].get(str(res['w_pooled']))} cross-fitted gain "
            f"{res['cross_fitted']['pooled']['noref']['difference']} ({time.time() - t0:.0f} s)")
    best = max((lab for lab, _ in variants), key=lambda lab: rec["variants"][lab]["cross_fitted"]["pooled"]["noref"]["difference"])
    rec["chosen_by_cross_fit"] = best
    rec["one_at_a_time"] = [lab for lab, _ in ONE_AT_A_TIME]
    if "chosen" in rec:
        rec["chosen_reading"] = chosen_reading(data, rec["chosen"])
    RECORD.write_text(json.dumps(rec, indent=1, default=float))
    pd.concat([t.assign(variant=lab) for lab, t in per_mol.items() if lab in dict(ONE_AT_A_TIME) or lab == best]).to_parquet(SIMS / "development_per_molecule.parquet")
    log(f"best by the cross-fitted pooled noref gain: {best}")


def chosen_reading(data: dict, chosen: dict) -> dict:
    """The chosen variant at its w on the development folds against w = 0: per dataset and pooled, every answer and by
    the answer's class, under no reference and board-like, with the share of molecules that rise and that fall; the
    gain of each fold; and how the places move."""
    v, w = chosen["variant"], float(chosen["w"])
    frames = []
    for ds, (d, mols) in data.items():
        t = table(mols, d, v, ws=(0.0, w)).set_index("molecule_id")
        t["dataset"], t["klass"], t["fold"] = ds, d.klass.reindex(t.index).to_numpy(), d.fold.reindex(t.index).to_numpy()
        frames.append(t)
    t = pd.concat(frames)
    b, n = t[t.w == 0], t[t.w == w]
    n = n.loc[b.index]
    out = {"w": w, "variant": v}
    groups = {**{ds: (b.dataset == ds).to_numpy() for ds in data}, "pooled": np.ones(len(b), bool)}
    for g, sel in groups.items():
        out[g] = {}
        for k in ("every", "annotated", "pubchem_only"):
            s = sel if k == "every" else sel & (b.klass == k).to_numpy()
            out[g][k] = {c: {**paired(b[c].to_numpy()[s], n[c].to_numpy()[s]),
                             "share_rising": round(float((n[c].to_numpy()[s] > b[c].to_numpy()[s]).mean()), 4) if s.any() else None,
                             "share_falling": round(float((n[c].to_numpy()[s] < b[c].to_numpy()[s]).mean()), 4) if s.any() else None}
                         for c in ("noref", "twins")}
    out["by_fold_noref"] = {f: round(float(n.noref[(b.fold == f).to_numpy()].mean() - b.noref[(b.fold == f).to_numpy()].mean()), 4) for f in sorted(set(b.fold))}
    pb, pn = b.place_nolib.to_numpy(), n.place_nolib.to_numpy()
    out["places_library_off"] = {"answer_first_before": int((pb == 1).sum()), "answer_first_after": int((pn == 1).sum()),
                                 "first_lost": int(((pb == 1) & (pn != 1)).sum()), "first_gained": int(((pb != 1) & (pn == 1)).sum()),
                                 "at_2_to_100_before": int(((pb >= 2) & (pb <= 100)).sum()),
                                 "of_those_rising": int(((pb >= 2) & (pb <= 100) & (pn < pb)).sum()),
                                 "of_those_falling": int(((pb >= 2) & (pb <= 100) & (pn > pb)).sum())}
    return out


def summarise(t: pd.DataFrame) -> dict:
    """At every w: the pooled noref MRR@25; w* the best pooled; the cross-fitted reading (w chosen on the other folds);
    the per-dataset readings at w*, paired against w = 0, with rises and falls."""
    pooled = t.groupby("w").noref.mean()
    wstar = float(pooled.idxmax())
    out = {"pooled_noref_at_w": {str(w): round(float(x), 4) for w, x in pooled.items()}, "w_pooled": wstar}
    folds = sorted(set(t.fold))
    chosen, cross = {}, []
    for f in folds:
        tr = t[t.fold != f].groupby("w").noref.mean()
        wf = float(tr.idxmax())
        chosen[f] = wf
        cross.append(t[(t.fold == f) & (t.w == wf)].assign(w_fold=wf))
    cross = pd.concat(cross).set_index("molecule_id")
    base = t[t.w == 0].set_index("molecule_id").loc[cross.index]
    out["w_by_fold"] = chosen
    out["cross_fitted"] = {"pooled": {c: paired(base[c].to_numpy(), cross[c].to_numpy()) for c in ("noref", "twins")}}
    at = t[t.w == wstar].set_index("molecule_id")
    b0 = t[t.w == 0].set_index("molecule_id")
    out["at_w_pooled"] = {}
    for ds in DEV:
        s = b0.dataset == ds
        out["cross_fitted"][ds] = {c: paired(base.loc[base.dataset == ds, c].to_numpy(), cross.loc[cross.dataset == ds, c].to_numpy()) for c in ("noref", "twins")}
        out["at_w_pooled"][ds] = {c: paired(b0.loc[s, c].to_numpy(), at.loc[b0.index[s], c].to_numpy()) for c in ("noref", "twins")}
    return out


# ------------------------------------------------------------------------------------------------- the external check

def cmd_external(a) -> None:
    rec = json.loads(RECORD.read_text())
    lab = a.variant or rec["chosen"]["label"]
    v = rec["variants"][lab]["variant"] if lab in rec["variants"] else rec["chosen"]["variant"]
    w = float(a.w if a.w is not None else rec["chosen"]["w"])
    first = rec.get("external")
    if first and (first["variant"] != v or first["w"] != w or not a.recount):
        raise SystemExit("the external check was read already: the first reading counts")
    rec["external"] = {"started": first["started"] if first else time.strftime("%Y-%m-%d %H:%M:%S"), "variant": v, "label": lab, "w": w}
    if first:  # the same variant and w counted again: the molecules without a candidate counted at 0 (17 November 2026)
        rec["external"]["recounted"] = {"when": time.strftime("%Y-%m-%d %H:%M:%S"), "why": "the first count left out the molecule without a candidate "
                                        "(467 of CASMI 2022 transfer's 468, 171 of the key row's 172); it counts at 0 in the base and the term alike. "
                                        "The same variant and w; no other variant was read on the external check",
                                        "first_count": {k: first[k] for k in EXTERNAL if k in first}}
    RECORD.write_text(json.dumps(rec, indent=1, default=float))
    out = {}
    for ds in EXTERNAL:
        d, mols = load(ds)
        chk = check_reproduction(d, mols)
        t = table(mols, d, v, ws=(0.0, w)).set_index("molecule_id")
        b, n = t[t.w == 0], t[t.w == w]
        n = n.loc[b.index]
        dd = d.loc[b.index]
        never = ~dd.trained_on & dd.reachable & dd.no_reference_left
        strata = {"whole dataset": np.ones(len(dd), bool)}
        if ds == "casmi2022_transfer":
            strata = {"key row: never seen, no reference spectrum left, annotated answer": (never & (dd.klass == "annotated")).to_numpy(),
                      "PubChem-only answers of the same stratum": (never & (dd.klass == "pubchem_only")).to_numpy(),
                      "the whole stratum (never seen, no reference spectrum left)": never.to_numpy(), **strata}
        out[ds] = {"reproduction": chk, "board-like (twins hidden)": {s: paired(b.twins.to_numpy()[sel], n.twins.to_numpy()[sel]) for s, sel in strata.items()},
                   "no reference": {s: paired(b.noref.to_numpy()[sel], n.noref.to_numpy()[sel]) for s, sel in strata.items()}}
        log(f"{ds}: {json.dumps(out[ds]['board-like (twins hidden)'])}")
    key = out["casmi2022_transfer"]["board-like (twins hidden)"]["key row: never seen, no reference spectrum left, annotated answer"]
    out["forecast"] = {"rule": "the board has moved by 0.26 to 0.57 of the key row's gain (the protocol)", "board_now": 0.409,
                       "range": [round(0.409 + 0.26 * key["difference"], 4), round(0.409 + 0.57 * key["difference"], 4)]}
    rec["external"].update(out)
    RECORD.write_text(json.dumps(rec, indent=1, default=float))


def cmd_stress(a) -> None:
    """The diagnosis, after the external check: the chosen variant at its w on GNPS timsTOF stress's never-seen
    molecules of folds 0 to 4, by the answer's class. The development datasets hold one PubChem-only answer; this set
    holds many. It chooses nothing."""
    rec = json.loads(RECORD.read_text())
    d = molecules(STRESS)
    sel = d.fold.isin(["0", "1", "2", "3", "4"]) & ~d.trained_on
    d, mols = load(STRESS, only=set(d.index[sel]))
    chk = check_reproduction(d, mols)
    rec["stress_diagnosis"] = {"reproduction": chk, **chosen_reading({STRESS: (d, mols)}, rec["chosen"])}
    RECORD.write_text(json.dumps(rec, indent=1, default=float))
    x = rec["stress_diagnosis"][STRESS]
    log(f"{STRESS}: {chk}; " + "; ".join(f"{k} {c}: {x[k][c].get('n')} {x[k][c].get('difference')} {x[k][c].get('interval')}" for k in x for c in x[k]))


def fmt(x: dict, sign: bool = True) -> str:
    if not x or not x.get("n"):
        return "no molecule"
    lo, hi = x["interval"]
    return f"{x['difference']:+.4f} [{lo:+.4f}, {hi:+.4f}]"


NAMES = {"enveda_natural_products": "Enveda natural products", "timsbench_plant_standards": "TIMS Bench plant standards",
         "public_natural_products": "Public natural products, never seen", "pooled": "the three, pooled",
         "casmi2022_transfer": "CASMI 2022 transfer", "casmi2017": "CASMI 2017", STRESS: "GNPS timsTOF stress, never seen"}


def cmd_page(a) -> None:
    rec = json.loads(RECORD.read_text())
    ch, cr, ex = rec["chosen"], rec["chosen_reading"], rec["external"]
    c22 = ex["casmi2022_transfer"]["board-like (twins hidden)"]
    key = c22["key row: never seen, no reference spectrum left, annotated answer"]
    pub = c22["PubChem-only answers of the same stratum"]
    st = rec["stress_diagnosis"][STRESS]
    pl = cr["places_library_off"]
    L = ["# A structural-consensus term: read, not adopted (17 November 2026)", "",
         "**The result.** A term that raises a candidate whose structural relatives the spectra also favour gains on the development folds "
         f"(no reference, pooled, cross-fitted: {fmt(rec['variants'][ch['label']]['cross_fitted']['pooled']['noref'])}; board-like "
         f"{fmt(rec['variants'][ch['label']]['cross_fitted']['pooled']['twins'])}), but not on the external check. On CASMI 2022 transfer's key row "
         f"(never seen, no reference spectrum left, annotated answer; {key['n']} molecules) board-like MRR@25 moves by {fmt(key)}, and on the "
         f"PubChem-only answers of the same stratum ({pub['n']}) by {fmt(pub)}. The term is not made a scorer of the stage. The development "
         f"datasets hold {cr['pooled']['pubchem_only']['noref']['n']} PubChem-only answer among {cr['pooled']['every']['noref']['n']} molecules, so they "
         "could not show the loss on PubChem-only answers; GNPS timsTOF stress, read afterwards as a diagnosis, shows the same direction.", "",
         "## The term", "",
         "For each molecule's first 100 candidates by the default set's score (`ranker-glacier-fragments-analogues`, library off):", "",
         "    consensus(i) = sum over j != i of p_j * sim(i, j)^k",
         "    new score(i) = score(i) + w * consensus(i)", "",
         "p is a softmax of s / T over the 100, s the full score (variant a) or the score without the prior, that is without the class term and "
         "the literature counts (variant b). sim is the Tanimoto of Morgan count fingerprints (2,048 bits; radius 2, or radius 1). The other "
         "variants: the maximum over j in place of the sum (c), only the candidates of i's formula (d), the kernel k = 3 (e), and j = i included. "
         "w is chosen by a one-dimensional search of MRR@25 under the \"no reference\" condition (every reference spectrum of the molecule hidden), "
         "pooled over the development molecules: folds 0 to 4 of Enveda natural products (168), TIMS Bench plant standards (17) and the molecules "
         "of Public natural products the ranker never saw (844). The cross-fitted reading chooses w on four folds and reads the fifth. Every other "
         "weight of the default set is held.", "",
         "The harness (`scripts/consensus_term.py`) re-orders the default set's library-off run (its `ranked.parquet`, each molecule's best 100 "
         "with every term) and assembles the library conditions as `pipeline_readings.py` does. At w = 0 it gives every place of the reading in "
         f"the branch `pubchem-only-share`: {sum(v['places_that_differ'] for v in rec['reproduction'].values())} places differ over the "
         f"{sum(v['molecules'] for v in rec['reproduction'].values()):,} development molecules, and 0 on the external check and the stress set.", "",
         "## The development folds", "",
         "Each variant changes one thing from variant a (T = 1, the sum, every formula, k = 1, Morgan radius 2, j != i). Gains are paired by "
         "molecule against the default set, cross-fitted, with a 95 % bootstrap interval.", "",
         "| variant | w (each fold) | pooled, no reference | pooled, board-like | Enveda, no reference | Enveda, board-like | Public NP never seen, no reference |",
         "|---|---|---|---|---|---|---|"]
    for lab in rec["one_at_a_time"]:
        v = rec["variants"][lab]
        cf = v["cross_fitted"]
        ws_ = ", ".join(f"{x:g}" for x in sorted(set(v["w_by_fold"].values())))
        L.append(f"| {lab}{' (chosen)' if lab == ch['label'] else ''} | {ws_} | {fmt(cf['pooled']['noref'])} | {fmt(cf['pooled']['twins'])} | "
                 f"{fmt(cf['enveda_natural_products']['noref'])} | {fmt(cf['enveda_natural_products']['twins'])} | {fmt(cf['public_natural_products']['noref'])} |")
    L += ["", f"The full grid ({len(rec['variants'])} variants, `--grid`) has no variant better by more than the noise: its best, "
          f"`{rec['chosen_by_cross_fit']}`, reads {fmt(rec['variants'][rec['chosen_by_cross_fit']]['cross_fitted']['pooled']['noref'])}. "
          "A flatter p (T 3 to 10) beats the sharp one, and p from the evidence beats p from the full score.", "",
          f"**The chosen variant**: {ch['label']}, w = {ch['w']:g}. Why: {ch['why']}.", "",
          "| molecules | n | no reference | rise / fall | board-like | rise / fall |", "|---|---:|---|---|---|---|"]
    for g in ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products", "pooled"):
        x = cr[g]["every"]
        L.append(f"| {NAMES[g]} | {x['noref']['n']} | {fmt(x['noref'])} | {x['noref']['share_rising']:.1%} / {x['noref']['share_falling']:.1%} | "
                 f"{fmt(x['twins'])} | {x['twins']['share_rising']:.1%} / {x['twins']['share_falling']:.1%} |")
    L += ["", "Every fold gains under no reference (" + ", ".join(f"fold {f}: {v:+.4f}" for f, v in cr["by_fold_noref"].items()) + "). "
          f"Library off, the answer is first for {pl['answer_first_before']} molecules before and {pl['answer_first_after']} after "
          f"({pl['first_gained']} gained, {pl['first_lost']} lost); of the {pl['at_2_to_100_before']} answers at places 2 to 100, "
          f"{pl['of_those_rising']} rise and {pl['of_those_falling']} fall. The risk named before the reading is real: a consensus term favours "
          "the centre of a family, and about one molecule in ten falls.", "",
          "## The external check (read once)", "",
          f"The chosen variant at w = {ch['w']:g}, board-like (twins hidden), paired by molecule against the default set:", "",
          "| CASMI 2022 transfer | n | default set | with the term | difference | rise / fall |", "|---|---:|---:|---:|---|---|"]
    for lab, x in c22.items():
        L.append(f"| {lab} | {x['n']} | {x['base']:.4f} | {x['new']:.4f} | {fmt(x)} | {x['higher']} / {x['lower']} |")
    x = ex["casmi2017"]["board-like (twins hidden)"]["whole dataset"]
    L += [f"| CASMI 2017, whole dataset | {x['n']} | {x['base']:.4f} | {x['new']:.4f} | {fmt(x)} | {x['higher']} / {x['lower']} |", "",
          f"The forecast: the board has moved by 0.26 to 0.57 of the key row's gain, so {ex['forecast']['range'][0]:.3f} to "
          f"{ex['forecast']['range'][1]:.3f} against 0.409, inside the board's noise of 0.03; and the PubChem-only answers, which the key row "
          "leaves out, lose. The first count left out CASMI 2022 transfer's molecule without a candidate; the record keeps that count, and the "
          "table counts it at 0 in both (the same variant and w; no other variant was read on the external check).", "",
          "## The diagnosis: the answer's class", "",
          "The development datasets are natural products with annotated answers. GNPS timsTOF stress (never-seen molecules of folds 0 to 4), "
          "read after the external check and choosing nothing, holds PubChem-only answers:", "",
          "| GNPS timsTOF stress, never seen | n | no reference | board-like |", "|---|---:|---|---|"]
    for k, lab in (("every", "every answer"), ("annotated", "annotated answers"), ("pubchem_only", "PubChem-only answers")):
        L.append(f"| {lab} | {st[k]['noref']['n']} | {fmt(st[k]['noref'])} | {fmt(st[k]['twins'])} |")
    L += ["", "The term gains on annotated answers and loses on PubChem-only ones there too, as on CASMI 2022 transfer. It did not gain on "
          "CASMI 2022 transfer's annotated answers, the key row, either.", "",
          "## Cost", "",
          "Not a scorer, so nothing ships. Measured here: the fingerprints and the 100 x 100 similarities of 232,376 candidates took 31 s on 5 "
          "processes; for the hidden test's about 400 molecules (40,000 candidates) that is about 6 s on 4 cores (estimated from that rate, not "
          "measured on Kaggle). It needs RDKit, which the notebook already ships.", "",
          "## Reproduce", "",
          "    .venv/bin/python -I pipeline/results/isomer_rank/scripts/consensus_term.py sims",
          "    .venv/bin/python -I pipeline/results/isomer_rank/scripts/consensus_term.py development --grid",
          "    .venv/bin/python -I pipeline/results/isomer_rank/scripts/consensus_term.py choose --variant \"b, T 3\" --w 12 --why ...",
          "    .venv/bin/python -I pipeline/results/isomer_rank/scripts/consensus_term.py external",
          "    .venv/bin/python -I pipeline/results/isomer_rank/scripts/consensus_term.py sims --datasets gnps_timstof_stress",
          "    .venv/bin/python -I pipeline/results/isomer_rank/scripts/consensus_term.py stress",
          "    .venv/bin/python -I pipeline/results/isomer_rank/scripts/consensus_term.py page", "",
          f"The runs read: `{rec['tree']}` (view `{rec['view']}`), the default set's library-off runs and formula-only's library runs; the "
          "similarities are cached in this checkout's `build/isomer_rank/consensus/`. The record: [consensus_term.json](consensus_term.json).", ""]
    PAGE.write_text("\n".join(L))
    log(f"wrote {PAGE}")


def cmd_choose(a) -> None:
    rec = json.loads(RECORD.read_text())
    v = rec["variants"][a.variant]
    rec["chosen"] = {"label": a.variant, "variant": v["variant"], "w": float(a.w), "why": a.why}
    RECORD.write_text(json.dumps(rec, indent=1, default=float))
    log(f"chosen: {a.variant}, w {a.w}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sims")
    s.add_argument("--processes", type=int, default=5)
    s.add_argument("--datasets", nargs="+", default=list(DEV + EXTERNAL), choices=DEV + EXTERNAL + (STRESS,))
    s = sub.add_parser("development")
    s.add_argument("--grid", action="store_true", help="also every combination of the variants' choices")
    s = sub.add_parser("choose")
    s.add_argument("--variant", required=True)
    s.add_argument("--w", type=float, required=True)
    s.add_argument("--why", required=True)
    s = sub.add_parser("external")
    s.add_argument("--variant")
    s.add_argument("--w", type=float)
    s.add_argument("--recount", action="store_true", help="count the same variant and w again (bookkeeping only)")
    sub.add_parser("stress")
    sub.add_parser("page")
    a = ap.parse_args()
    {"page": cmd_page, "stress": cmd_stress, "sims": cmd_sims, "development": cmd_development, "choose": cmd_choose, "external": cmd_external}[a.cmd](a)


if __name__ == "__main__":
    main()
