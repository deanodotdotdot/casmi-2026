"""A deeper or better shortlist for the default set of weights (ranker-glacier-fragments-analogues), every weight held:
the harness that reads shortlist variants on the evaluation datasets from the default set's runs, without running the
stage once per variant (17 November 2026; the results page: pipeline/results/isomer_rank/shortlist_depth.md).

The default set computes GLACIER's cosine and the fragment, loss and analogue terms on each molecule's first 100
candidates by the ranker-only score (the prior, a times the formula fit, b times the ranker's cosine). This harness
computes, once per dataset, each candidate's shortlist-free raw values over a pool deeper than any variant reads (the
first DEPTH by the ranker-only score and the first QUOTA of each class): the fragment explanation matrices E (one per
query spectrum), the losses each candidate can make and the molecule's observed loss strengths, the analogue
closeness K, and GLACIER's cosine where a simulation is held. A variant is then a choice of rows per molecule (the
shortlist: every term centred over it, the equal centring) and of the rows that get GLACIER's term; the terms are
centred over the variant's own shortlist exactly as fragment_term.molecule_terms and analogue_term.molecule_terms do,
and combined and ordered as combiner.combine and score.order do. With the shortlist of 100 it gives the default set's
place of the answer for every molecule, library off and board-like (`read` prints the check against the reading).

  prepare DATASET   the base table (every candidate of the chosen molecules: prior, formula, spectral, the ranker-only
                    score and ranks) and the pool's raw values: build/shortlist_depth/<dataset>/
  need              the structures each variant family needs simulated that no store or cache holds, by priority
  simulate          GLACIER on a list of structures, appended to this checkout's cache in chunks (resumable)
  glacier DATASET   GLACIER's cosine of the pool's rows whose simulation is held (the stores, the caches)
  read              each variant's place of the answer per molecule (library off and board-like), per dataset
  summary           each variant paired against the default (MRR@25, hit@25, 95 % bootstrap intervals)
  external          the external check's rows on CASMI 2022 transfer (key row, PubChem-only answers, stratum, dataset)

The day's commands (results page, section "Reproduce"):

  .venv/bin/python -I pipeline/results/isomer_rank/scripts/shortlist_depth.py prepare enveda_natural_products
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/shortlist_depth.py glacier enveda_natural_products
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/shortlist_depth.py need --datasets enveda_natural_products --out LIST
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/shortlist_depth.py simulate LIST
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/shortlist_depth.py glacier enveda_natural_products --own-cache-only
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/shortlist_depth.py read --datasets enveda_natural_products --tag _dev
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/shortlist_depth.py summary --datasets enveda_natural_products --tag _dev
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import pickle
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

from pipeline.paths import INPUTS, OUT  # noqa: E402
from pipeline.isomer_rank import combiner, score as S, scorers, simulated  # noqa: E402
from pipeline.isomer_rank import REFERENCE_DIR  # noqa: E402

SET = "ranker-glacier-fragments-analogues"
LABEL = SET.replace("-", "_")
BASELINE = Path("/home/dean/mass-spec-pubchem-only-share/build/evaluation_runs/branches/pubchem-only-share")  # the default set's runs (read-only)
READING = ROOT / "pipeline/results/evaluation/readings/pubchem-only-share/per_molecule.csv"
VIEW = "up_to_3_spectra"
WORK = OUT / "shortlist_depth"
CACHE = OUT / "glacier" / "cache" / "MH_35eV"  # this checkout's cache (simulated.CACHE)
READ_CACHES = [CACHE, INPUTS / "glacier" / "cache" / "MH_35eV",
               Path("/home/dean/mass-spec-pubchem-only-share/build/glacier/cache/MH_35eV")]  # read first; values are the stores' bit for bit
DEPTH, QUOTA = 1000, 100
# The follow-up (17 November 2026, afternoon): the same variants on top of the class-share natural-product prior drawn before
# the shortlist (branch exp-structure-prior, its set NP_SET), the development read on the real and the pseudo-PubChem-only view.
NP_SET = "ranker-glacier-fragments-analogues-npshare-before"
NP_ALL = OUT / "shortlist_depth" / "np_all"  # every candidate's NP-likeness (copied from exp-structure-prior's build/structure_prior/np_all)
READ_CACHES.append(Path("/home/dean/mass-spec-exp-structure-prior/build/glacier/cache/MH_35eV"))  # read only
CUT = 25
SEED = 0
N_PNP = 150


# ------------------------------------------------------------------------------------------------- the molecules

def molecule_sets() -> dict:
    """{dataset: [molecule ids]} of this experiment: the development molecules (folds 0 to 4: Enveda natural products,
    TIMS Bench plant standards, a seeded sample of N_PNP never-seen molecules of Public natural products) and the
    external check (CASMI 2022 transfer's molecules the ranker never saw with no reference spectrum left)."""
    pm = pd.read_csv(READING)
    pm = pm[pm.view == VIEW]
    dev = pm.fold.astype(str) != "external_check"
    out = {}
    for ds in ("enveda_natural_products", "timsbench_plant_standards"):
        out[ds] = sorted(pm[(pm.dataset == ds) & dev].case_id)
    p = pm[(pm.dataset == "public_natural_products") & dev & ~pm.trained_on.astype(bool)]
    out["public_natural_products"] = sorted(p.case_id.sample(N_PNP, random_state=SEED))
    c = pm[pm.dataset == "casmi2022_transfer"]
    stratum = ~c.trained_on.astype(bool) & c.reachable.astype(bool) & (c.n_target_references_surviving.fillna(0) == 0)
    out["casmi2022_transfer"] = sorted(c[stratum].case_id)
    out["casmi2022_transfer_rest"] = sorted(c[~stratum].case_id)
    out["casmi2017"] = sorted(pm[pm.dataset == "casmi2017"].case_id)
    return out


# ------------------------------------------------------------------------------------------------ the base table

def dataset_of(name: str) -> str:
    """The evaluation dataset of a molecule set's name (casmi2022_transfer_rest: CASMI 2022 transfer's molecules outside the stratum)."""
    return name[:-len("_rest")] if name.endswith("_rest") else name


def run_dir(ds: str) -> Path:
    return BASELINE / dataset_of(ds) / VIEW


def base(ds: str, keep: list[str], processes: int, log=print) -> dict:
    """The stage's first steps for the molecules `keep` of `ds` as stage.run computes them (the candidates, one per
    key; the ranker's cosine from the dev cache; the prior; the ranker-only score), restricted to those molecules."""
    from pipeline.isomer_rank.stage import CANDIDATE_COLUMNS
    run = run_dir(ds)
    rec = json.loads((run / f"isomer_rank_{LABEL}_nolib" / "record.json").read_text())
    spectra, cosines = Path(rec["input"]["spectra"]), rec["input"]["cosines"]
    cand = run / "formula_to_isomer"
    mols = pq.read_table(cand / "molecules.parquet", columns=["molecule_id"]).to_pandas()
    molecules = sorted(mols.molecule_id)
    cfg = combiner.configure(SET, molecules, S.Q, log=lambda *a: None)
    t = pq.read_table(cand / "candidates.parquet", columns=CANDIDATE_COLUMNS)
    mol = pc.index_in(t.column("molecule_id"), value_set=pa.array(molecules, pa.string())).to_numpy().astype(np.int64)
    keys = t.column("key").combine_chunks().cast(pa.string())
    ki = pc.dictionary_encode(keys).indices.to_numpy().astype(np.int64)
    _, first = np.unique(mol * (int(ki.max()) + 1) + ki, return_index=True)
    rows = np.sort(first)
    mol = mol[rows]
    col = {c: t.column(c).to_numpy(zero_copy_only=False)[rows] for c in CANDIDATE_COLUMNS if c not in ("molecule_id", "key")}
    keys = keys.take(pa.array(rows))
    del t
    cos, without, _ = scorers.ranker_cosine(cfg.ranker, cand, spectra, molecules, mol, rows, ki[rows], None, cosines, processes, processes, log)
    if without.any():
        raise SystemExit(f"{ds}: {int(without.sum())} molecules without a ranker cosine; the harness does not carry the no-cosine rule")
    ann = S.annotated(col)
    w = cfg.weights
    prior = S.prior(ann, mol, col["pmid_count"], col["patent_count"], cfg.lam, S.Q, len(molecules), n_taxa=col["n_taxa"], organism=0.0)
    sw = cfg.shortlist_weights
    s1 = S.terms(ann, mol, col["formula_llr"], col["pmid_count"], col["patent_count"], sw["a"], sw["lambda"], S.Q, len(molecules), cosine=cos, b=sw["b"],
                 n_taxa=col["n_taxa"], organism=0.0)["score"]
    sel = np.isin(np.array(molecules, object)[mol], np.array(keep, object))
    perm, _ = S.order(mol, s1, col["formula_rank"], None)
    rank = np.empty(len(mol), np.int64)
    pm_ = mol[perm]
    rank[perm] = np.arange(len(perm)) - np.searchsorted(pm_, pm_) + 1
    # the rank within the class (annotated, PubChem-only) by the same order
    crank = np.empty(len(mol), np.int64)
    for a in (True, False):
        pa_ = perm[ann[perm] == a]
        mm = mol[pa_]
        crank[pa_] = np.arange(len(pa_)) - np.searchsorted(mm, mm) + 1
    b = pd.DataFrame({"molecule_id": np.array(molecules, object)[mol], "row": rows, "key": keys.to_numpy(zero_copy_only=False), "mol": mol,
                      "formula_key": col["formula_key"], "formula_rank": col["formula_rank"], "annotated": ann, "prior": prior,
                      "formula": S.per_row(w["formula"], mol) * np.asarray(col["formula_llr"], np.float64),
                      "spectral": S.per_row(w["cosine"], mol) * cos, "s1": s1, "ranker_rank": rank, "class_rank": crank})[sel].reset_index(drop=True)
    return {"base": b, "spectra": spectra, "cand": cand, "molecules": molecules, "cfg": cfg, "analogue_hide": Path(rec["input"].get("analogue_hide") or run / "hide_noref.parquet")}


# ------------------------------------------------------------------------------------------------- the pool's raw values

_G: dict = {}


def _molecule_raw(task):
    """One molecule's raw values over its pool rows: (mid, structs-valid, E per spectrum, spectrum weights, can, strength,
    fp-valid, K). Reads the forked globals _G (spectra, analogues, library fingerprints)."""
    from pipeline.isomer_rank import analogue as A
    from pipeline.isomer_rank import analogue_term as AT
    from pipeline.isomer_rank import fragment_term as FT
    from pipeline.isomer_rank import fragments as F
    mid, code, smiles, keys = task
    sp = FT.prepared(_G["spectra_of"](code))
    structs = [F.structure(s) for s in smiles]
    valid = np.array([s is not None for s in structs], bool)
    tables: dict = {}
    E = [F.explain(structs, s, tables).astype(np.float32) for s, _ in sp] if sp and valid.any() else []
    W = [s.w for s, _ in sp]
    strength = np.zeros(len(F.LOSS_NAMES))
    for s, adduct in sp:
        st = F.loss_strengths(s).copy()
        drop = FT.ADDUCT_LOSSES.get(adduct)
        if drop is not None:
            st[F.LOSS_NAMES.index(drop)] = 0.0
        strength = np.maximum(strength, st)
    can = F.can_lose(structs).astype(np.float64) if valid.any() else np.zeros((len(structs), len(F.LOSS_NAMES)))
    an = _G["found"].get(mid, A.Analogues.empty())
    fps = [A.fingerprint(s) for s in smiles]
    fvalid = np.array([f is not None for f in fps], bool)
    K = np.zeros(len(smiles))
    if len(an) and fvalid.any():
        afp = _G["structures"].of(an.key)[0]
        cf = np.stack([f if f is not None else np.zeros(A.N_FP_BYTES, np.uint8) for f in fps])
        T = A.tanimoto(cf, afp)
        T = np.where(np.asarray(keys, object)[:, None] == np.asarray(an.key, object)[None, :], 1.0, T)
        T[~fvalid] = 0.0
        K = (T * np.asarray(an.sim, np.float64)[None, :] ** AT.POWER).max(1)
    return mid, {"valid": valid, "E": E, "W": W, "has_spectra": bool(sp), "can": can, "strength": strength, "fvalid": fvalid, "K": K,
                 "has_analogues": len(an) > 0}


def np_weights() -> tuple[float, float]:
    import os
    from pipeline.isomer_rank import weights as W
    if os.environ.get("SHORTLIST_DEPTH_NP"):  # the checks against a stage run at other weights only (check-base --set)
        wa, wp = (float(x) for x in os.environ["SHORTLIST_DEPTH_NP"].split(","))
        return wa, wp
    blk = W.COMBINER[NP_SET]
    assert blk.get("np_before_shortlist") is True
    return float(blk["np_annotated"]), float(blk["np_pubchem_only"])


def view_prior(b: pd.DataFrame, use_np: bool, pseudo: bool) -> tuple[np.ndarray, np.ndarray]:
    """(prior, annotated) of every row of the base table under a view: the default's class term or the class-share
    natural-product form of NP_SET (structure_prior.share_spread, as stage.run computes it); the pseudo-PubChem-only view
    re-classes each accepted answer as PubChem-only with literature counts 0 (exp-structure-prior's `Full.view`)."""
    from pipeline.isomer_rank import structure_prior as SP
    from pipeline.isomer_rank import weights as W
    mol = b.mol.to_numpy()
    ans = b.answer.to_numpy(bool)
    ann = b.annotated.to_numpy(bool) & ~(ans if pseudo else False)
    pop = np.where(ans, 0.0, b["pop"].to_numpy()) if pseudo else b["pop"].to_numpy()
    n_mol = int(mol.max()) + 1
    spread = None
    if use_np:
        wa, wp = np_weights()
        spread = SP.share_spread(mol, ann, b["np"].to_numpy(np.float64), wa, wp)
    lam = float(W.COMBINER["ranker"]["lambda"])
    return S.class_term(ann, mol, S.Q, n_mol, spread) + lam * pop, ann


def augment(ds: str, b: pd.DataFrame, cand: Path) -> None:
    """The columns of the follow-up: the literature counts' pop, NP-likeness (NP_ALL), whether the row is an accepted
    answer, and each row's rank by the ranker-only score under the class-share NP prior, real and pseudo view."""
    t = pq.read_table(cand / "candidates.parquet", columns=["pmid_count", "patent_count"])
    rows = b.row.to_numpy()
    b["pop"] = S.pop(t.column("pmid_count").to_numpy(zero_copy_only=False)[rows], t.column("patent_count").to_numpy(zero_copy_only=False)[rows])
    npa = pd.read_parquet(NP_ALL / f"{dataset_of(ds)}.parquet", columns=["molecule_id", "key", "np"])
    b["np"] = b[["molecule_id", "key"]].merge(npa, on=["molecule_id", "key"], how="left", validate="many_to_one").np.to_numpy()
    acc = accepted(ds)
    b["answer"] = [k in acc.get(m, ()) for m, k in zip(b.molecule_id.to_numpy(), b.key.to_numpy())]
    # the recorded prior is the default view's: check
    p0, _ = view_prior(b, False, False)
    err = float(np.abs(p0 - b.prior.to_numpy()).max())
    if err > 1e-9:
        raise SystemExit(f"{ds}: the prior recomputed from the flags differs from the stage's by {err}")
    for col, pseudo in (("rank_np", False), ("rank_np_pseudo", True)):
        pr, _ = view_prior(b, True, pseudo)
        s1 = pr + b.formula.to_numpy() + b.spectral.to_numpy()
        mol = b.mol.to_numpy()
        perm, _ = S.order(mol, s1, b.formula_rank.to_numpy(), None)
        rank = np.empty(len(mol), np.int64)
        pm_ = mol[perm]
        rank[perm] = np.arange(len(perm)) - np.searchsorted(pm_, pm_) + 1
        b[col] = rank


def pool_mask(b: pd.DataFrame, depth: int = DEPTH, quota: int = QUOTA) -> np.ndarray:
    return ((b.ranker_rank <= depth) | (b.class_rank <= quota)).to_numpy()


def prepare(ds: str, processes: int, log=print) -> None:
    from pipeline.isomer_rank import analogue as A
    from pipeline.isomer_rank import analogue_term
    from pipeline.isomer_rank.reference import Reference
    from pipeline.isomer_rank.stage import smiles_of
    sets = molecule_sets()
    keep = sets[ds]
    out = WORK / ds
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    B = base(ds, keep, processes, log)
    b = B["base"]
    augment(ds, b, B["cand"])
    pool = pool_mask(b) | (b.rank_np <= DEPTH).to_numpy() | (b.rank_np_pseudo <= DEPTH).to_numpy()
    b["pool"] = pool
    pr = b[pool].sort_values("row")
    sm = smiles_of(B["cand"] / "candidates.parquet", pr.row.to_numpy())
    b["smiles"] = None
    b.loc[pr.index, "smiles"] = sm
    b.to_parquet(out / "base.parquet", index=False)
    log(f"[{ds}] base: {len(b):,} candidates of {b.molecule_id.nunique()} molecules, pool {int(pool.sum()):,} ({time.time() - t0:.0f} s)")
    # the spectra, as the stage's fragment and analogue scorers read them
    fspec, of_mol, _ = scorers.query_spectra(B["spectra"], B["molecules"])
    f_off = fspec["off"]

    def spectra_of(m):
        return [(fspec["mz"][f_off[i]:f_off[i + 1]], fspec["it"][f_off[i]:f_off[i + 1]], fspec["precursor"][i], fspec["adduct"][i]) for i in of_mol.get(m, [])]

    ref = Reference(REFERENCE_DIR)
    index = A.AnalogueIndex(ref, log=log)
    codes = sorted(set(pr.mol))
    molecules = B["molecules"]

    def query_of(m):
        idx = of_mol.get(m, [])
        return A.query_spectra({"ms2_mzs": [fspec["mz"][f_off[i]:f_off[i + 1]] for i in idx], "ms2_normalized_intensities": [fspec["it"][f_off[i]:f_off[i + 1]] for i in idx],
                                "precursor_mz": [fspec["precursor"][i] for i in idx], "adduct": [fspec["adduct"][i] for i in idx]})

    hidden = A.read_hide(B["analogue_hide"], ref, molecules=set(keep))[0]
    t1 = time.time()
    found = index.find({molecules[m]: query_of(int(m)) for m in codes}, hidden, processes=processes)
    log(f"[{ds}] analogue search: {len(found)} molecules ({time.time() - t1:.0f} s)")
    _G.update(spectra_of=spectra_of, found=found, structures=A.Structures())
    assert analogue_term.POWER == 3
    tasks = []
    for m, g in pr.groupby("mol", sort=True):
        g = g.sort_values("row")
        tasks.append((molecules[int(m)], int(m), b.loc[g.index, "smiles"].tolist(), g.key.tolist()))
    raw = {}
    t1 = time.time()
    with mp.get_context("fork").Pool(processes) as p:
        for i, (mid, r) in enumerate(p.imap_unordered(_molecule_raw, tasks, chunksize=1)):
            raw[mid] = r
            if (i + 1) % 25 == 0:
                log(f"[{ds}]   {i + 1} of {len(tasks)} molecules ({time.time() - t1:.0f} s)")
    # the pool rows of each molecule, in row order (the order the raw arrays follow)
    rows_of = {mid: g.sort_values("row").row.to_numpy() for mid, g in pr.groupby("molecule_id")}
    with open(out / "raw.pkl", "wb") as f:
        pickle.dump({"raw": raw, "rows_of": rows_of}, f, protocol=5)
    json.dump({"dataset": ds, "molecules": len(keep), "pool": int(pool.sum()), "depth": DEPTH, "quota": QUOTA, "seconds": round(time.time() - t0, 1),
               "spectra": str(B["spectra"]), "analogue_hide": str(B["analogue_hide"])}, open(out / "prepare.json", "w"), indent=1)
    log(f"[{ds}] raw values of {len(raw)} molecules ({time.time() - t1:.0f} s); total {time.time() - t0:.0f} s")


# ------------------------------------------------------------------------------------------------------- GLACIER

def held(smiles: set, log=print, own_cache_only: bool = False) -> dict:
    stores = [d for d in ([CACHE] if own_cache_only else READ_CACHES + list(simulated.STORES)) if Path(d).is_dir()]
    cfg = combiner.configure(SET, [], S.Q, log=lambda *a: None)
    return simulated.store_lookup(stores, smiles, glacier_sha256=cfg.glacier["glacier_sha256"], log=log)


def glacier(ds: str, processes: int, log=print, only_missing: bool = True, own_cache_only: bool = False) -> None:
    """GLACIER's cosine of every pool row of a molecule with a comparable spectrum whose simulation is held, written to
    glacier.parquet (row, cosine); rows already there are kept."""
    out = WORK / ds
    b = pd.read_parquet(out / "base.parquet", columns=["molecule_id", "row", "mol", "pool", "smiles"])
    b = b[b.pool]
    have = pd.read_parquet(out / "glacier.parquet") if (out / "glacier.parquet").exists() else pd.DataFrame({"row": [], "cosine": []})
    todo = b[~b.row.isin(set(have.row))] if only_missing else b
    rec = json.loads((out / "prepare.json").read_text())
    molecules = sorted(pd.read_parquet(run_dir(ds) / "formula_to_isomer" / "molecules.parquet", columns=["molecule_id"]).molecule_id)
    t0 = time.time()
    spectra, _ = simulated.query_spectra(Path(rec["spectra"]), molecules)
    mine = set(b.molecule_id)
    (out / "comparable.json").write_text(json.dumps(sorted(molecules[m] for m in spectra if molecules[m] in mine)))
    log(f"[{ds}] query spectra ({time.time() - t0:.0f} s)")
    todo = todo[todo.mol.isin(set(spectra))]
    t0 = time.time()
    sims = held(set(todo.smiles), log, own_cache_only)
    todo = todo[todo.smiles.isin(set(sims))]
    log(f"[{ds}] lookup: {len(sims):,} held ({time.time() - t0:.0f} s)")
    t0 = time.time()
    cos = simulated.cosines(todo.mol.to_numpy(), todo.smiles.tolist(), spectra, sims, processes=processes)
    new = pd.DataFrame({"row": todo.row.to_numpy(), "cosine": cos})
    allc = pd.concat([have, new], ignore_index=True).drop_duplicates("row", keep="last")
    allc.to_parquet(out / "glacier.parquet", index=False)
    log(f"[{ds}] GLACIER cosines: {len(new):,} new, {len(allc):,} in all ({time.time() - t0:.0f} s)")


def simulate(listfile: Path, chunk: int, log=print) -> None:
    """GLACIER on the structures of `listfile` (one SMILES per line, in priority order) that no store or cache holds, one
    process of simulated.THREADS threads, appended to this checkout's cache every `chunk` structures."""
    from pipeline.glacier import CHECKPOINT
    cfg = combiner.configure(SET, [], S.Q, log=lambda *a: None)
    want = [x for x in Path(listfile).read_text().split("\n") if x]
    have = held(set(want), log)
    todo = [x for x in dict.fromkeys(want) if x not in have]
    log(f"simulate: {len(want):,} structures, {len(todo):,} not held")
    t0 = time.time()
    for a in range(0, len(todo), chunk):
        part = todo[a:a + chunk]
        simulated.simulate_missing(part, CHECKPOINT, cfg.glacier["glacier_sha256"], processes=1, threads=simulated.THREADS, log=log, cache=CACHE,
                                   max_raised_share=0.05)
        el = time.time() - t0
        log(f"simulate: {a + len(part):,} of {len(todo):,} ({el:.0f} s, {(a + len(part)) / el:.1f} per second)")


# ------------------------------------------------------------------------------------------------------ the variants

class Data:
    """One dataset's base table, the pool's raw values and GLACIER's cosines, ready for the variants."""

    def __init__(self, ds: str):
        from pipeline.isomer_rank import analogue_term, fragment_term
        self.ds = ds
        d = WORK / ds
        b = pd.read_parquet(d / "base.parquet")
        assert (np.diff(b.row.to_numpy()) > 0).all()
        self.b = b
        with open(d / "raw.pkl", "rb") as f:
            r = pickle.load(f)
        self.raw, self.rows_of = r["raw"], r["rows_of"]
        cfg = combiner.configure(SET, [], S.Q, log=lambda *a: None)
        self.w = {k: float(v) for k, v in cfg.weights.items()}
        self.eps_frag, self.eps_ana = float(cfg.eps["frag"]), float(cfg.eps["ana"])
        assert self.eps_frag == fragment_term.EPS and self.eps_ana == analogue_term.EPS
        self.mol = b.mol.to_numpy()
        self.row = b.row.to_numpy()
        self.prior, self.formula, self.spectral = (b[c].to_numpy(np.float64) for c in ("prior", "formula", "spectral"))
        self.s1 = b.s1.to_numpy(np.float64)
        self.formula_rank = b.formula_rank.to_numpy(np.int64)
        self.rr, self.cr = b.ranker_rank.to_numpy(), b.class_rank.to_numpy()
        self.ann = b.annotated.to_numpy(bool)
        self.fk = b.formula_key.to_numpy()
        self.keys = b.key.to_numpy()
        self.ids = b.molecule_id.to_numpy()
        self.smiles = b.smiles.to_numpy()
        self.pool = b.pool.to_numpy(bool)
        self.view = ("plain", False)
        # each molecule's slice of the base table and its pool rows' positions in the raw arrays
        self.bounds = np.flatnonzero(np.r_[True, self.mol[1:] != self.mol[:-1], True])
        self.mids = [self.ids[self.bounds[i]] for i in range(len(self.bounds) - 1)]
        self.pidx = np.full(len(b), -1, np.int64)
        for i, mid in enumerate(self.mids):
            a, z = self.bounds[i], self.bounds[i + 1]
            pr = self.rows_of.get(mid)
            if pr is None:
                continue
            sl = np.arange(a, z)[self.pool[a:z]]
            assert (self.row[sl] == pr).all()
            self.pidx[sl] = np.arange(len(pr))
        self.load_glacier()

    def set_view(self, use_np: bool, pseudo: bool) -> None:
        """The prior of a view (view_prior): the default's or the class-share NP form, the real or the pseudo-PubChem-only
        classes; the ranker-only score and each row's rank by it follow (the deep rules read `rr`)."""
        self.prior, self.ann = view_prior(self.b, use_np, pseudo)
        self.s1 = self.prior + self.formula + self.spectral
        perm, _ = S.order(self.mol, self.s1, self.formula_rank, None)
        pm = self.mol[perm]
        self.rr = np.empty(len(perm), np.int64)
        self.rr[perm] = np.arange(len(perm)) - np.searchsorted(pm, pm) + 1
        self.view = ("np" if use_np else "plain", pseudo)

    def load_glacier(self):
        d = WORK / self.ds
        self.gcos = np.full(len(self.b), np.nan)
        self.comparable = set()
        if (d / "glacier.parquet").exists():
            g = pd.read_parquet(d / "glacier.parquet")
            pos = np.searchsorted(self.row, g.row.to_numpy())
            ok = (pos < len(self.row)) & (self.row[np.minimum(pos, len(self.row) - 1)] == g.row.to_numpy())
            self.gcos[pos[ok]] = g.cosine.to_numpy()[ok]
        if (d / "comparable.json").exists():
            self.comparable = set(json.loads((d / "comparable.json").read_text()))
        self.has_cmp = np.array([m in self.comparable for m in self.ids], bool)

    def terms(self, short: np.ndarray) -> tuple:
        """frag, loss and ana of every row (zero outside the shortlist `short`, bool per row), each centred over the
        shortlisted rows of its formula with equal weights: fragment_term.molecule_terms and analogue_term.molecule_terms
        on the raw values."""
        n = len(self.b)
        frag, loss, ana = np.zeros(n), np.zeros(n), np.zeros(n)
        if (short & ~self.pool).any():
            raise ValueError("a shortlisted row outside the pool")
        for i, mid in enumerate(self.mids):
            a, z = self.bounds[i], self.bounds[i + 1]
            sl = np.arange(a, z)[short[a:z]]
            if len(sl) == 0:
                continue
            r = self.raw[mid]
            p = self.pidx[sl]
            fk = self.fk[sl]
            valid = r["valid"][p]
            if r["E"] and valid.any():
                groups = []
                for k in np.unique(fk):
                    v = np.flatnonzero((fk == k) & valid)
                    if len(v):
                        groups.append((v, np.ones(len(v)) / len(v)))
                f = np.zeros(len(sl))
                for E_all, w in zip(r["E"], r["W"]):
                    E = E_all[p].astype(np.float64)
                    logE = np.log(self.eps_frag + E)
                    for v, wv in groups:
                        f[v] += (logE[v] - np.log(self.eps_frag + wv @ E[v])) @ w
                f /= len(r["E"])
                lo = np.zeros(len(sl))
                can = r["can"][p]
                for v, wv in groups:
                    lo[v] = (can[v] - wv @ can[v]) @ r["strength"]
                frag[sl], loss[sl] = f, lo
            fv = r["fvalid"][p]
            if r["has_analogues"] and fv.any():
                K = r["K"][p]
                out = np.zeros(len(sl))
                for k in np.unique(fk):
                    v = np.flatnonzero((fk == k) & fv)
                    if len(v):
                        wv = np.ones(len(v)) / len(v)
                        out[v] = np.log(self.eps_ana + K[v]) - np.log(self.eps_ana + wv @ K[v])
                ana[sl] = out
        return frag, loss, ana

    def first(self, score: np.ndarray, n: int, within: np.ndarray | None = None) -> np.ndarray:
        """bool per row: each molecule's first `n` rows by `score` (score.order's tie rule), among `within` when given."""
        sc = score if within is None else np.where(within, score, -np.inf)
        perm, _ = S.order(self.mol, sc, self.formula_rank, None)
        pm = self.mol[perm]
        rank = np.empty(len(perm), np.int64)
        rank[perm] = np.arange(len(perm)) - np.searchsorted(pm, pm) + 1
        out = rank <= n
        return out if within is None else out & within

    def evaluate(self, short: np.ndarray, glac: np.ndarray, shortlisted_first: bool = False, terms=None) -> dict:
        """The order of a variant: the shortlist `short` (the centring and the cheap terms), GLACIER's term on `glac`;
        returns the score, the order and the count of GLACIER rows without a simulation."""
        frag, loss, ana = self.terms(short) if terms is None else terms
        w = self.w
        sim = np.where(glac & self.has_cmp, w["glacier"] * self.gcos, np.nan)
        missing = int((glac & self.has_cmp & np.isnan(self.gcos)).sum())
        fragment = w["frag"] * frag + w["loss"] * loss
        analogue = w["ana"] * ana
        total = self.prior
        for x in (self.formula, self.spectral, sim, fragment, analogue):
            total = total + np.nan_to_num(x, nan=0.0)
        perm, _ = S.order(self.mol, total, self.formula_rank, None, shortlisted=short if shortlisted_first else None)
        return {"total": total, "perm": perm, "missing": missing, "frag": frag, "loss": loss, "ana": ana}

    def cheap(self, short: np.ndarray, terms=None) -> np.ndarray:
        frag, loss, ana = self.terms(short) if terms is None else terms
        w = self.w
        total = self.prior
        for x in (self.formula, self.spectral, w["frag"] * frag + w["loss"] * loss, w["ana"] * ana):
            total = total + x
        return total


def variants() -> dict:
    """{name: (shortlist rule, GLACIER rule, shortlisted_first)}; a rule maps (Data, cache of terms) to bool per row."""
    def deep(n):
        return lambda d: d.rr <= n

    def quota(n_ann, n_pub, n_all=0):
        return lambda d: (d.rr <= n_all) | ((d.cr <= n_ann) & d.ann) | ((d.cr <= n_pub) & ~d.ann)

    v = {"default_100": ("deep", deep(100), None, False)}
    for n in (200, 300, 500):
        v[f"deep_{n}"] = ("deep", deep(n), None, False)
    for D in (500, 1000):
        for K in (100, 200, 300):
            v[f"cascade_{D}_g{K}"] = ("cascade", deep(D), K, False)
    v["quota_100_100"] = ("deep", quota(100, 100), None, False)
    v["quota_100all_50pub"] = ("deep", quota(0, 50, 100), None, False)
    return v


def variants_np() -> dict:
    """The follow-up's variants on top of NP_SET (its prior set by Data.set_view): the base (the set itself, 100), deeper
    shortlists, and the cascade (cheap terms on the first 500, GLACIER on the first 100 or 200 by the score with them)."""
    def deep(n):
        return lambda d: d.rr <= n

    v = {"base_100": ("deep", deep(100), None, False)}
    for n in (150, 200, 300):
        v[f"deep_{n}"] = ("deep", deep(n), None, False)
    for K in (100, 200):
        v[f"cascade_500_g{K}"] = ("cascade", deep(500), K, False)
    return v


VIEWS = {"plain": (False, False), "plain_pseudo": (False, True), "np": (True, False), "np_pseudo": (True, True)}


def apply(d: Data, spec, shortlisted_first: bool | None = None, memo: dict | None = None) -> dict:
    kind, rule, K, sf = spec
    sf = sf if shortlisted_first is None else shortlisted_first
    short = rule(d)
    key = short.tobytes()
    memo = {} if memo is None else memo
    if key not in memo:
        memo[key] = d.terms(short)
    t = memo[key]
    if kind == "deep":
        glac = short
    else:
        glac = d.first(d.cheap(short, t), K, within=short)
    r = d.evaluate(short, glac, sf, terms=t)
    r["short"], r["glac"] = short, glac
    return r


PRIORITY = (("cascade_500_g100", "cascade_1000_g100"),
            ("deep_200", "quota_100_100", "quota_100all_50pub", "cascade_500_g200", "cascade_1000_g200"),
            ("deep_300", "cascade_500_g300", "cascade_1000_g300"),
            ("deep_500",))


def need_np(datasets: list[str], views: list[str], levels: list[list[str]], out: Path, log=print) -> None:
    """need() for the follow-up's variants (variants_np) under the views given, by levels of priority."""
    vs = variants_np()
    order, seen = [], set()
    data = {}
    for ds in datasets:
        data[ds] = Data(ds)
    for level, names in enumerate(levels):
        for ds in datasets:
            d = data[ds]
            want = np.zeros(len(d.b), bool)
            for view in views:
                d.set_view(*VIEWS[view])
                memo: dict = {}
                for name in names:
                    kind, rule, K, _ = vs[name]
                    short = rule(d)
                    if (short & ~d.pool).any():
                        raise SystemExit(f"{ds} {view} {name}: a shortlisted row outside the pool")
                    if kind == "deep":
                        glac = short
                    else:
                        t = memo.setdefault(short.tobytes(), d.terms(short))
                        glac = d.first(d.cheap(short, t), K, within=short)
                    want |= glac & d.has_cmp & np.isnan(d.gcos)
            new = [x for x in dict.fromkeys(d.smiles[want].tolist()) if x not in seen]
            seen.update(new)
            order += new
            log(f"need: level {level} ({', '.join(names)}), {ds}: {len(new):,} structures (in all {len(order):,})")
    Path(out).write_text("\n".join(order) + "\n")


def need(datasets: list[str], out: Path, log=print) -> None:
    """The structures the variants need simulated that no store or cache held when glacier.parquet was written, in
    priority order (PRIORITY, then the datasets in the order given), one SMILES per line, to `out`; with counts."""
    vs = variants()
    order, seen = [], set()
    counts = {}
    for level, names in enumerate(PRIORITY):
        for ds in datasets:
            d = Data(ds)
            memo: dict = {}
            want = np.zeros(len(d.b), bool)
            for name in names:
                kind, rule, K, _ = vs[name]
                short = rule(d)
                if kind == "deep":
                    glac = short
                else:
                    t = memo.setdefault(short.tobytes(), d.terms(short))
                    glac = d.first(d.cheap(short, t), K, within=short)
                want |= glac & d.has_cmp & np.isnan(d.gcos)
            new = [x for x in dict.fromkeys(d.smiles[want].tolist()) if x not in seen]
            seen.update(new)
            order += new
            counts[f"{level}|{ds}"] = len(new)
            log(f"need: priority {level} ({', '.join(names)}), {ds}: {len(new):,} structures (in all {len(order):,})")
    Path(out).write_text("\n".join(order) + "\n")
    Path(str(out) + ".json").write_text(json.dumps(counts, indent=1))


# ------------------------------------------------------------------------------------------------------ the readings

def promoted(ds: str, cond: str = "twins") -> dict:
    """formula-only's library hits under the condition (pipeline_readings.orders): {molecule_id: [keys in order]}."""
    r = pq.read_table(run_dir(ds) / f"isomer_rank_formula_only_{cond}" / "ranked.parquet", columns=["molecule_id", "rank", "key", "promoted"]).to_pandas()
    r = r[r.promoted].sort_values(["molecule_id", "rank"])
    return {m: g.key.tolist() for m, g in r.groupby("molecule_id")}


def accepted(ds: str) -> dict:
    from pipeline.evaluation import catalog
    return catalog.answers(dataset_of(ds)).groupby("case_id").metric_key.agg(set).to_dict()


def places(d: Data, perm: np.ndarray, acc: dict, promo: dict | None, depth: int = 1000) -> dict:
    """{molecule_id: the answer's place} in the order `perm` (library off), with `promo`'s keys set first (the board-like
    condition, as pipeline_readings.orders assembles it); NaN beyond `depth` or when no answer is a candidate."""
    pm = d.mol[perm]
    bnd = np.flatnonzero(np.r_[True, pm[1:] != pm[:-1], True])
    out = {}
    for i in range(len(bnd) - 1):
        seg = perm[bnd[i]:bnd[i + 1]]
        mid = d.ids[seg[0]]
        ks = d.keys[seg[:depth]].tolist()
        if promo:
            first = promo.get(mid, [])
            seen = set(first)
            ks = first + [k for k in ks if k not in seen]
        a = acc.get(mid, ())
        out[mid] = next((j + 1 for j, k in enumerate(ks) if k in a), np.nan)
    return out


def mrr(p) -> np.ndarray:
    p = np.asarray(p, np.float64)
    return np.where(p <= CUT, 1.0 / np.where(np.isnan(p), 1, p), 0.0)


def paired(a, b, n: int = 4000, seed: int = 0) -> dict:
    """b - a per molecule: the mean and a 95 % bootstrap interval over molecules, of MRR@25 and hit@25."""
    out = {}
    for name, f in (("mrr@25", mrr), ("hit@25", lambda p: (np.asarray(p, np.float64) <= CUT).astype(float))):
        x, y = f(a), f(b)
        dlt = y - x
        g = np.random.default_rng(seed)
        bs = dlt[g.integers(0, len(dlt), (n, len(dlt)))].mean(1) if len(dlt) else np.zeros(1)
        out[name] = {"before": round(float(x.mean()), 4), "after": round(float(y.mean()), 4), "diff": round(float(dlt.mean()), 4),
                     "ci": [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)],
                     "molecules_up": int((dlt > 0).sum()), "molecules_down": int((dlt < 0).sum())}
    return out


def read(datasets: list[str], names: list[str] | None, shortlisted_first: bool = False, log=print, tag: str = "", view: str = "plain") -> dict:
    """Each variant's places (library off and board-like) on each dataset, written per molecule, and the check of the
    default's against the reading. `view` (VIEWS): the prior the variants are drawn on; with the NP views the variants
    are variants_np's."""
    use_np, pseudo = VIEWS[view]
    vs = variants_np() if use_np else variants()
    names = names or list(vs)
    pmr = pd.read_csv(READING)
    pmr = pmr[pmr.view == VIEW].set_index("case_id")
    res = {}
    for ds in datasets:
        d = Data(ds)
        d.set_view(use_np, pseudo)
        acc, promo = accepted(ds), promoted(ds)
        memo: dict = {}
        rows = []
        for name in names:
            t0 = time.time()
            r = apply(d, vs[name], shortlisted_first if shortlisted_first else None, memo)
            p_nolib, p_twins = places(d, r["perm"], acc, None), places(d, r["perm"], acc, promo)
            short, glac = r["short"], r["glac"]
            n_short = pd.Series(short).groupby(d.mol).sum()
            n_glac = pd.Series(glac & d.has_cmp).groupby(d.mol).sum()
            new_glac = pd.Series(glac & d.has_cmp & ~(d.rr <= 100)).groupby(d.mol).sum()
            is_ans = np.array([k in acc.get(m, ()) for m, k in zip(d.ids, d.keys)], bool)
            in_short = pd.Series(short & is_ans).groupby(d.ids).any()
            in_glac = pd.Series(glac & is_ans).groupby(d.ids).any()
            miss = pd.Series(glac & d.has_cmp & np.isnan(d.gcos)).groupby(d.ids).sum()
            for mid in d.mids:
                rows.append({"dataset": ds, "case_id": mid, "variant": name, "place_nolib": p_nolib.get(mid, np.nan), "place_twins": p_twins.get(mid, np.nan),
                             "answer_in_shortlist": bool(in_short.get(mid, False)), "answer_in_glacier_rows": bool(in_glac.get(mid, False)),
                             "glacier_missing": int(miss.get(mid, 0))})
            res[(ds, name)] = {"missing_glacier": r["missing"], "shortlist_mean": float(n_short.mean()), "glacier_mean": float(n_glac.mean()),
                               "glacier_beyond_first_100_mean": float(new_glac.mean())}
            log(f"[{ds}] {name}: {time.time() - t0:.0f} s, GLACIER rows without a simulation {r['missing']:,}, shortlist {n_short.mean():.0f}, "
                f"GLACIER {n_glac.mean():.0f} per molecule ({new_glac.mean():.1f} beyond the first 100)")
        absent = sorted(set(molecule_sets()[ds]) - set(d.mids))  # a molecule without a candidate: no place under any variant
        for name in names:
            for mid in absent:
                rows.append({"dataset": ds, "case_id": mid, "variant": name, "place_nolib": np.nan, "place_twins": np.nan,
                             "answer_in_shortlist": False, "answer_in_glacier_rows": False, "glacier_missing": 0})
        if absent:
            log(f"[{ds}] {len(absent)} molecules without a candidate: no place ({absent[:3]})")
        t = pd.DataFrame(rows)
        t.to_parquet(WORK / ds / f"places{tag}.parquet", index=False)
        # the check: the default's places against the reading's
        dd = t[t.variant == "default_100"].set_index("case_id") if "default_100" in names and view == "plain" else None
        if dd is not None:
            ref = pmr.loc[dd.index]
            for cond in ("nolib", "twins"):
                a = dd[f"place_{cond}"].where(dd[f"place_{cond}"] <= 100)
                b = ref[f"place_{LABEL}_{cond}"]
                same = ((a == b) | (a.isna() & b.isna())).mean()
                log(f"[{ds}] check: default_100's place equals the reading's ({cond}) for {same:.4f} of {len(a)} molecules")
                res[(ds, "check_" + cond)] = float(same)
    return res


def summarise(datasets: list[str], tag: str = "", groups: dict | None = None, cond: str = "twins", complete_only: bool = True,
              base_name: str = "default_100") -> dict:
    """Each variant against default_100, paired by molecule, on each dataset (or on named groups of molecules:
    {name: (dataset, [ids])}), under the condition `cond` (twins: board-like)."""
    out = {}
    targets = groups or {ds: (ds, None) for ds in datasets}
    for gname, (ds, ids) in targets.items():
        t = pd.read_parquet(WORK / ds / f"places{tag}.parquet")
        if ids is not None:
            t = t[t.case_id.isin(set(ids))]
        w = t.pivot(index="case_id", columns="variant", values=f"place_{cond}")
        miss = t.pivot(index="case_id", columns="variant", values="glacier_missing") if "glacier_missing" in t else None
        base = w[base_name]
        for v in w.columns:
            ok = np.ones(len(w), bool) if miss is None or not complete_only else (miss[v] == 0).to_numpy()
            out[(gname, v)] = {"molecules": int(ok.sum()), "molecules_without_all_simulations": int((~ok).sum()),
                               **paired(base.to_numpy()[ok], w[v].to_numpy()[ok])}
    return out


def external(tag: str, complete_only: bool = True) -> dict:
    """The external check's rows on CASMI 2022 transfer, board-like, each variant paired against the default: the key
    row (never seen by the ranker, no reference spectrum left, annotated answer), the PubChem-only answers of the same
    stratum, the stratum, and the whole dataset (the stratum's table and the rest's, when the rest was read)."""
    pm = pd.read_csv(READING)
    pm = pm[(pm.view == VIEW) & (pm.dataset == "casmi2022_transfer")].set_index("case_id")
    t = pd.read_parquet(WORK / "casmi2022_transfer" / f"places{tag}.parquet")
    rest = WORK / "casmi2022_transfer_rest" / f"places{tag}.parquet"
    stratum = sorted(t.case_id.unique())
    po = pm.pubchem_only.astype(bool)
    groups = {"key row (annotated answer)": [m for m in stratum if not po[m]], "PubChem-only answers": [m for m in stratum if po[m]], "stratum": stratum}
    out = {}
    for g, ids in groups.items():
        for k, v in summarise([], tag, {g: ("casmi2022_transfer", ids)}, complete_only=complete_only).items():
            out[k] = v
    if rest.exists():
        both = pd.concat([t, pd.read_parquet(rest)], ignore_index=True)
        tmp = WORK / "casmi2022_transfer_all"
        tmp.mkdir(exist_ok=True)
        both.to_parquet(tmp / f"places{tag}.parquet", index=False)
        for k, v in summarise([], tag, {"whole dataset": ("casmi2022_transfer_all", None)}, complete_only=complete_only).items():
            out[k] = v
    comp = t.groupby("variant")[["answer_in_shortlist", "answer_in_glacier_rows"]].mean().round(3).to_dict(orient="index")
    out[("composition", "stratum")] = comp
    return out


STRUCTURE_STAGE = Path("/home/dean/mass-spec-exp-structure-prior/build/structure_prior/stage")  # its stage's runs of NP_SET (read-only)


def check_base(ds: str, log=print, run_name: str = NP_SET) -> dict:
    """The harness's base_100 (NP_SET's own shortlist and terms) against exp-structure-prior's stage run of NP_SET on
    `ds` (library off): each molecule's first 100 and first 25 keys, compared molecule by molecule."""
    d = Data(ds)
    d.set_view(True, False)
    r = apply(d, variants_np()["base_100"])
    perm = r["perm"]
    pm = d.mol[perm]
    bnd = np.flatnonzero(np.r_[True, pm[1:] != pm[:-1], True])
    mine = {d.ids[perm[bnd[i]]]: d.keys[perm[bnd[i]:bnd[i + 1]]][:100].tolist() for i in range(len(bnd) - 1)}
    st = pq.read_table(STRUCTURE_STAGE / dataset_of(ds) / f"isomer_rank_{run_name.replace('-', '_')}_nolib" / "ranked.parquet",
                       columns=["molecule_id", "rank", "key"]).to_pandas().sort_values(["molecule_id", "rank"])
    theirs = {m: g.key.tolist() for m, g in st.groupby("molecule_id")}
    same100 = sum(mine[m] == theirs.get(m) for m in mine)
    same25 = sum(mine[m][:25] == theirs.get(m, [])[:25] for m in mine)
    out = {"dataset": ds, "molecules": len(mine), "same_first_100": same100, "same_first_25": same25, "missing_glacier": r["missing"]}
    log(f"[{ds}] base_100 against the stage's run of {run_name}: the first 100 equal for {same100} of {len(mine)} molecules, the first 25 for {same25}; "
        f"GLACIER rows without a simulation {r['missing']}")
    return out


DEV_SETS = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products")


def objective(tag: str, log=print) -> dict:
    """The follow-up's rule: each variant of variants_np against base_100, pooled over the development molecules whose
    GLACIER rows are all simulated in both views (places<tag>_np and places<tag>_np_pseudo), the real and the pseudo
    view's paired MRR@25 change, and 0.64 x real + 0.36 x pseudo."""
    tabs = {v: pd.concat([pd.read_parquet(WORK / ds / f"places{tag}_{v}.parquet") for ds in DEV_SETS]) for v in ("np", "np_pseudo")}
    out = {}
    for var in sorted(tabs["np"].variant.unique()):
        if var == "base_100":
            continue
        piv = {v: (t.pivot(index="case_id", columns="variant", values="place_twins"), t.pivot(index="case_id", columns="variant", values="glacier_missing"),
                   t.pivot(index="case_id", columns="variant", values="answer_in_shortlist")) for v, t in tabs.items()}
        ok = None
        for v, (_, miss, _) in piv.items():
            c = miss[var] == 0
            ok = c if ok is None else ok & c.reindex(ok.index).fillna(False)
        res = {"molecules": int(ok.sum()), "molecules_without_all_simulations": int((~ok).sum())}
        for v, (w, _, ins) in piv.items():
            sel = ok.reindex(w.index).fillna(False).to_numpy(bool)
            res[v] = paired(w["base_100"].to_numpy()[sel], w[var].to_numpy()[sel])
            res[v]["in_shortlist"] = [round(float(ins["base_100"][sel].mean()), 3), round(float(ins[var][sel].mean()), 3)]
        res["objective"] = round(0.64 * res["np"]["mrr@25"]["diff"] + 0.36 * res["np_pseudo"]["mrr@25"]["diff"], 5)
        out[var] = res
        r, q = res["np"]["mrr@25"], res["np_pseudo"]["mrr@25"]
        log(f"{var:18s} n={res['molecules']:3d}  real {r['diff']:+.4f} [{r['ci'][0]:+.4f}, {r['ci'][1]:+.4f}]  pseudo {q['diff']:+.4f} [{q['ci'][0]:+.4f}, "
            f"{q['ci'][1]:+.4f}]  objective {res['objective']:+.5f}  answers in the shortlist: pseudo {res['np_pseudo']['in_shortlist']}, real {res['np']['in_shortlist']}")
    return out


# ------------------------------------------------------------------------------------------------------ main

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("dataset")
    p.add_argument("--processes", type=int, default=4)
    g = sub.add_parser("glacier")
    g.add_argument("dataset")
    g.add_argument("--processes", type=int, default=4)
    g.add_argument("--own-cache-only", action="store_true", help="look the missing rows up in this checkout's cache only (what this experiment simulated)")
    s = sub.add_parser("simulate")
    s.add_argument("listfile")
    s.add_argument("--chunk", type=int, default=500)
    r = sub.add_parser("read")
    r.add_argument("--datasets", nargs="+", required=True)
    r.add_argument("--variants", nargs="*", default=None)
    r.add_argument("--shortlisted-first", action="store_true")
    r.add_argument("--tag", default="")
    r.add_argument("--view", default="plain", choices=list(VIEWS))
    n = sub.add_parser("need")
    n.add_argument("--datasets", nargs="+", required=True)
    n.add_argument("--out", required=True)
    sm = sub.add_parser("summary")
    sm.add_argument("--datasets", nargs="+", required=True)
    sm.add_argument("--tag", default="")
    sm.add_argument("--cond", default="twins")
    sm.add_argument("--base", default="default_100")
    nn = sub.add_parser("need-np")
    nn.add_argument("--datasets", nargs="+", required=True)
    nn.add_argument("--views", nargs="+", default=["np", "np_pseudo"])
    nn.add_argument("--levels", nargs="+", required=True, help="comma-separated variant names per level")
    nn.add_argument("--out", required=True)
    ob = sub.add_parser("objective")
    ob.add_argument("--tag", required=True)
    ob.add_argument("--out", default=None)
    cb = sub.add_parser("check-base")
    cb.add_argument("dataset")
    cb.add_argument("--run", default=NP_SET, help="the stage run's set (dev-share-two-before-shortlist: with SHORTLIST_DEPTH_NP=0.5654,2.4665)")
    e = sub.add_parser("external")
    e.add_argument("--tag", required=True)
    a = ap.parse_args()
    log = lambda x: print(time.strftime("%H:%M:%S"), x, flush=True)  # noqa: E731
    if a.cmd == "prepare":
        prepare(a.dataset, a.processes, log)
    elif a.cmd == "glacier":
        glacier(a.dataset, a.processes, log, own_cache_only=a.own_cache_only)
    elif a.cmd == "simulate":
        simulate(Path(a.listfile), a.chunk, log)
    elif a.cmd == "summary":
        res = summarise(a.datasets, a.tag, cond=a.cond, base_name=a.base)
        for (g, v), x in res.items():
            m, h = x["mrr@25"], x["hit@25"]
            print(f"{g:28s} {v:22s} n={x['molecules']:4d} (incomplete {x['molecules_without_all_simulations']:3d})  MRR@25 {m['before']:.3f} -> {m['after']:.3f}  {m['diff']:+.4f} [{m['ci'][0]:+.4f}, {m['ci'][1]:+.4f}] "
                  f"up {m['molecules_up']} down {m['molecules_down']}   hit@25 {h['diff']:+.4f} [{h['ci'][0]:+.4f}, {h['ci'][1]:+.4f}]")
    elif a.cmd == "objective":
        res = objective(a.tag, log)
        if a.out:
            Path(a.out).write_text(json.dumps(res, indent=1))
    elif a.cmd == "check-base":
        print(json.dumps(check_base(a.dataset, log, a.run)))
    elif a.cmd == "external":
        res = external(a.tag)
        (WORK / f"external{a.tag}.json").write_text(json.dumps({f"{k[0]}|{k[1]}": v for k, v in res.items()}, indent=1, default=str))
        for (g, v), x in res.items():
            if g == "composition":
                print("composition (share of the stratum's answers):", json.dumps(x))
                continue
            m, h = x["mrr@25"], x["hit@25"]
            print(f"{g:28s} {v:20s} n={x['molecules']:4d} (incomplete {x['molecules_without_all_simulations']:3d})  MRR@25 {m['before']:.3f} -> {m['after']:.3f} "
                  f"{m['diff']:+.4f} [{m['ci'][0]:+.4f}, {m['ci'][1]:+.4f}] up {m['molecules_up']} down {m['molecules_down']}   "
                  f"hit@25 {h['before']:.3f} -> {h['after']:.3f} {h['diff']:+.4f} [{h['ci'][0]:+.4f}, {h['ci'][1]:+.4f}]")
    elif a.cmd == "need-np":
        need_np(a.datasets, a.views, [x.split(",") for x in a.levels], Path(a.out), log)
    elif a.cmd == "need":
        need(a.datasets, Path(a.out), log)
    elif a.cmd == "read":
        res = read(a.datasets, a.variants, a.shortlisted_first, log, a.tag, a.view)
        print(json.dumps({f"{k[0]}|{k[1]}": v for k, v in res.items()}, indent=1, default=str))


if __name__ == "__main__":
    main()
