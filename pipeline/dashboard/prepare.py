"""Prepare the tables the query dashboard reads, one dataset at a time.

  .venv/bin/python -I pipeline/dashboard/prepare.py [DATASET ...] [--inputs F] [--processes N]

For each dataset named in the inputs file (pipeline/dashboard/inputs/remote_box.json; every one when none is named),
it reads the ranking stage's run of the default set of weights and writes build/dashboard/<dataset>/:

  queries.parquet      one row per query (the dataset's primary denominator): its answer, where the pipeline puts the
                       answer, its spectra in summary, its fold and what the ranker saw of it
  guesses.parquet      one row per guess at places 1 to 25 of each query, and one per accepted answer that stands past
                       place 25: the structure, the score and its terms, the share, the annotation, what the ranker and
                       the library saw of it, its closeness to the answer
  spectra.parquet      the queries' cleaned spectra, as the ranking stage read them
  simulations.parquet  GLACIER's [M+H]+ simulation at 35 eV of each guess the stores hold
  hide.parquet         the reference spectra hidden from each query (its own twins)
  record.json          written last: the inputs, the rules, the counts, the check against the reading

The order is the one Kaggle sees: the library on, with the query's own reference spectra (its twins) hidden so that
the answer cannot match itself. The stage puts first every candidate whose library cosine is 0.7 or more, by that
cosine, and then every other candidate by score (combiner.ORDER_RULE). The library cosine with the twins hidden is the
formula-only set's run of the same candidates under that condition (the library cosine does not depend on the set of
weights), so the order is rebuilt from the two runs as pipeline_readings.py builds its readings, and checked against
the reading of the default set (place of the first accepted answer, every molecule).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.dashboard import DEFAULT_INPUTS, GUESSES, REFERENCE, ROOT, TRAINING, WORK  # noqa: E402
from pipeline.paths import INPUTS, lock, main_checkout  # noqa: E402

PROCESSES = 12
KEEP = 100  # the candidates the ranking stage writes per molecule (its config's `keep`)
TWINS_RUN = "isomer_rank_formula_only_twins"  # the formula-only set's run with the query's own twins hidden, beside the candidates
CANDIDATE_COLUMNS = ["molecule_id", "key", "formula_llr", "biological", "cid", "pmid_count", "patent_count", "n_taxa", "in_coconut", "in_library",
                     "in_taxonomy", "in_pathway", "in_pubchemlite", "in_chebi", "in_norman", "chebi_id", "drugbank", "hmdb", "kegg", "lipidmaps",
                     "metabolights", "metabolomics_workbench", "charge", "labelled"]
RANKED_COLUMNS = ["molecule_id", "rank", "key", "smiles", "formula_key", "formula_rank", "score", "prior", "formula", "spectral", "fragment",
                  "analogue", "simulated", "source"]
ORDER_RULE = ("the library on, the query's own twins hidden: every candidate whose library cosine is at least the cutoff first, by that cosine "
              "descending, then by the library-off order; then every other candidate in the library-off order (score descending, ties by the "
              "formula's rank, then the candidates' order)")


def log(s: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {s}", flush=True)


def git_commit() -> str | None:
    try:
        c = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"], capture_output=True, text=True, check=True).stdout.strip()
        return c + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return None


# ------------------------------------------------------------------------------------------------------ the inputs

def absolute(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else (main_checkout() or ROOT) / p


def run_inputs(run: Path, weights_set: str) -> dict:
    """The run's inputs, from its record, and the twins run beside its candidates; stops on anything that does not fit."""
    rec = json.loads((run / "record.json").read_text())
    if rec.get("contract") != "ranked/v4":
        raise SystemExit(f"{run}: contract {rec.get('contract')}, not ranked/v4")
    if rec["config"]["weights_set"] != weights_set:
        raise SystemExit(f"{run}: a run of {rec['config']['weights_set']}, not {weights_set}")
    if rec["input"]["reference"] is not None:
        raise SystemExit(f"{run}: the library is on; the dashboard reads a run with the library off and adds the library order itself")
    if rec["config"].get("keep") != KEEP:
        raise SystemExit(f"{run}: the stage kept {rec['config'].get('keep')} candidates per molecule, not {KEEP}")
    candidates = absolute(rec["input"]["candidates"])
    twins = candidates.parent / TWINS_RUN
    trec = json.loads((twins / "record.json").read_text())
    if absolute(trec["input"]["candidates"]).resolve() != candidates.resolve():
        raise SystemExit(f"{twins} read other candidates than {candidates}")
    if trec["input"]["reference"] is None:
        raise SystemExit(f"{twins}: the library is off")
    hide = trec["input"]["hide"]
    hide = absolute(hide["path"] if isinstance(hide, dict) else hide)
    if hide.name != "hide_twins.parquet":
        raise SystemExit(f"{twins} hid {hide}, not the query's own twins")
    sims = rec["input"].get("simulations") or {}
    stores = [absolute(s) for s in sims.get("stores", [])] + ([absolute(sims["cache"])] if sims.get("cache") else [])
    return {"record": rec, "candidates": candidates, "twins": twins, "twins_record": trec, "hide": hide, "spectra": absolute(rec["input"]["spectra"]),
            "stores": [s for s in dict.fromkeys(stores) if s.is_dir()], "cutoff": float(trec["config"]["cutoff"])}


# ------------------------------------------------------------------------------------------------------ the order

def kaggle_order(ranked: pd.DataFrame, twins: pd.DataFrame, cutoff: float) -> pd.DataFrame:
    """The library-off run's rows with the twins run's library cosine, and `place`: the order with the library on.

    The stage writes each molecule's first KEEP (100) candidates of its order. A candidate past the library-off run's
    100 that the library promotes stands among the first places with the library on; it is taken from the twins run
    (which writes every promoted candidate first) with no score of the default set (`scored` false)."""
    t = twins.copy()
    t["promoted"] = np.nan_to_num(t.library_cosine.to_numpy(np.float64), nan=-np.inf) >= cutoff
    have = pd.MultiIndex.from_frame(ranked[["molecule_id", "key"]])
    extra = t[t.promoted & ~pd.MultiIndex.from_frame(t[["molecule_id", "key"]]).isin(have)]
    r = ranked.merge(t[["molecule_id", "key", "library_cosine", "library_spectra", "promoted"]], on=["molecule_id", "key"], how="left",
                     validate="one_to_one")
    r["promoted"] = r.promoted.fillna(False).astype(bool)
    r["scored"] = True
    extra = extra[["molecule_id", "key", "smiles", "formula_key", "formula_rank", "source", "library_cosine", "library_spectra", "promoted"]].assign(scored=False)
    r = pd.concat([r, extra], ignore_index=True)
    r["rank"] = r["rank"].astype("float64")
    hit = np.where(r.promoted, r.library_cosine, 0.0)
    perm = np.lexsort((r["rank"].fillna(np.inf).to_numpy(), -hit, ~r.promoted.to_numpy(bool), r.molecule_id.to_numpy()))
    r = r.iloc[perm].reset_index(drop=True)
    r["place"] = r.groupby("molecule_id", sort=False).cumcount() + 1
    r = r.rename(columns={"rank": "place_library_off"})
    return r


def first_answer_place(r: pd.DataFrame, accepted: dict, column: str) -> pd.Series:
    hit = r[[k in accepted.get(m, ()) for m, k in zip(r.molecule_id, r.key)]]
    return hit.groupby("molecule_id")[column].min()


# ------------------------------------------------------------------------------------------------------ the guesses' facts

def formulas(smiles: list[str]) -> list[str | None]:
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    RDLogger.DisableLog("rdApp.*")
    out = []
    for s in smiles:
        m = Chem.MolFromSmiles(s) if isinstance(s, str) and s else None
        out.append(CalcMolFormula(m) if m is not None else None)
    return out


def reference_counts(keys: list[str]) -> tuple[np.ndarray, list[str]]:
    """Per key: the number of reference spectra filed under it, and their count by adduct ("[M+H]+ 3, [M-H]- 1")."""
    from pipeline.isomer_rank.reference import Reference
    ref = Reference(REFERENCE)
    idx = ref.key_index(keys)
    sk = np.asarray(ref.spectrum_key, np.int64)
    sa = np.asarray(ref.spectrum_adduct, np.int64)
    want = np.zeros(len(ref.keys) + 1, bool)
    want[idx[idx >= 0]] = True
    rows = np.flatnonzero(want[sk])
    pairs = pd.DataFrame({"k": sk[rows], "a": sa[rows]}).value_counts().reset_index(name="n").sort_values(["k", "n"], ascending=[True, False])
    total = pairs.groupby("k").n.sum()
    text = pairs.groupby("k").apply(lambda g: ", ".join(f"{ref.adducts[a]} {n}" for a, n in zip(g.a, g.n)), include_groups=False)
    count = np.array([int(total.get(i, 0)) if i >= 0 else 0 for i in idx])
    by = [text.get(i, "") if i >= 0 else "" for i in idx]
    return count, by


def _nearest_kernel(parallel: bool = True):
    """numba: per query fingerprint, the highest Tanimoto similarity to a row of the list and its first row, as
    closeness.nearest computes them (the same values and the same row on ties), with the bound min(a, b) / max(a, b)
    on the bit counts skipping the rows that cannot beat the best so far. `parallel=False` compiles it without
    threads: the tests use it, since numba's thread pool in a process changes how GLACIER's simulations in that
    process add up, and the GLACIER test compares them with the stores bit for bit."""
    from numba import njit, prange

    @njit(inline="always")
    def popcount(x):
        x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
        x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
        x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
        return (x * np.uint64(0x0101010101010101)) >> np.uint64(56)

    @njit(parallel=parallel, cache=parallel)
    def kernel(q, fp, pop):
        n, words = q.shape[0], q.shape[1]
        best = np.full(n, np.nan)
        arg = np.full(n, -1, np.int64)
        for k in prange(n):
            qp = 0
            for w in range(words):
                qp += popcount(q[k, w])
            if qp == 0:
                continue
            b, j = -1.0, -1
            for i in range(fp.shape[0]):
                lp = pop[i]
                hi = max(qp, lp)
                bound = min(qp, lp) / hi
                if bound <= b:
                    continue
                inter = 0
                for w in range(words):
                    inter += popcount(q[k, w] & fp[i, w])
                t = inter / (lp + qp - inter)
                if t > b:
                    b, j = t, i
            if j >= 0:
                best[k], arg[k] = b, j
        return best, arg

    return kernel


def nearest_training(smiles: list[str], processes: int) -> pd.DataFrame:
    """Per SMILES: the Tanimoto similarity (Morgan, radius 2, 2,048 bits) to the nearest molecule of each of the ranker's
    two training lists, and that molecule's key (closeness.py's method and values, computed faster)."""
    import numba
    from pipeline.evaluation.answers_at_places_2_to_25 import closeness
    numba.set_num_threads(max(1, min(processes, numba.config.NUMBA_NUM_THREADS)))
    kernel = _nearest_kernel()
    fp, _, ok = closeness.fingerprints(smiles, processes)
    out = pd.DataFrame({"smiles": smiles})
    for name in closeness.LISTS:
        lib = np.load(TRAINING / f"{name}.npy")
        best, arg = kernel(np.ascontiguousarray(fp[ok]), lib, np.bitwise_count(lib).sum(axis=1, dtype=np.int64))
        keys = closeness.keys(name, TRAINING).molecule_key.to_numpy()
        b, k = np.full(len(smiles), np.nan), np.full(len(smiles), None, object)
        b[ok] = best
        k[np.flatnonzero(ok)] = np.where(arg >= 0, keys[np.maximum(arg, 0)], None)
        out[f"nearest_{name}"], out[f"nearest_{name}_key"] = b, k
    return out


def tanimoto_to_answers(guesses: pd.DataFrame, answers: dict, processes: int) -> np.ndarray:
    """Per guess: the highest Tanimoto similarity to one of its query's accepted answers (Morgan, radius 2, 2,048 bits)."""
    from pipeline.evaluation.answers_at_places_2_to_25 import closeness
    ans = sorted({s for v in answers.values() for s in v})
    afp, _, aok = closeness.fingerprints(ans, processes)
    at = {s: (afp[i] if aok[i] else None) for i, s in enumerate(ans)}
    gs = guesses.smiles.tolist()
    gfp, _, gok = closeness.fingerprints(gs, processes)
    out = np.full(len(gs), np.nan)
    for i, (m, ok) in enumerate(zip(guesses.molecule_id, gok)):
        if not ok:
            continue
        best = np.nan
        for s in answers.get(m, ()):
            a = at.get(s)
            if a is None:
                continue
            t = float(closeness.tanimoto(gfp[i:i + 1], a[None, :])[0])
            best = t if not np.isfinite(best) else max(best, t)
        out[i] = best
    return out


# ------------------------------------------------------------------------------------------------------ one dataset

def prepare(dataset: str, run: Path, weights_set: str, check_against: Path | None, train_keys: set, processes: int) -> dict:
    from pipeline.evaluation import catalog
    from pipeline.evaluation.answers_at_places_2_to_25 import closeness
    from pipeline.isomer_rank import annotation_kind, combiner
    from pipeline.isomer_rank import score as S
    from pipeline.isomer_rank import simulated

    t0 = time.time()
    out = WORK / dataset
    inp = run_inputs(run, weights_set)
    log(f"[{dataset}] the run {run}; the library cosines with the twins hidden from {inp['twins']}")

    pop = catalog.population(dataset)
    pop = pop[pop.in_primary_denominator].set_index("case_id")
    ans = catalog.answers(dataset)
    ans = ans[ans.case_id.isin(pop.index)]
    accepted = ans.groupby("case_id").metric_key.agg(set).to_dict()
    answer_smiles = ans.groupby("case_id").answer_smiles.agg(lambda s: sorted(set(s))).to_dict()

    ranked = pq.read_table(run / "ranked.parquet", columns=RANKED_COLUMNS).to_pandas()
    twins = pq.read_table(inp["twins"] / "ranked.parquet",
                          columns=["molecule_id", "key", "smiles", "formula_key", "formula_rank", "source", "library_cosine", "library_spectra"]).to_pandas()
    r = kaggle_order(ranked, twins, inp["cutoff"])
    log(f"[{dataset}] {len(r):,} candidates of {r.molecule_id.nunique():,} molecules; {int(r.promoted.sum()):,} promoted by the library, "
        f"{int((~r.scored).sum()):,} of them past the default set's first {KEEP} with the library off")

    # the share: a softmax of the score over the molecule's candidates the stage wrote (its first KEEP); the gap: the
    # score less the molecule's highest score
    s = r[r.scored]
    lse = s.groupby("molecule_id").score.agg(lambda x: float(np.logaddexp.reduce(x.to_numpy())))
    top = s.groupby("molecule_id").score.max()
    r["share"] = np.exp(r.score - r.molecule_id.map(lse))
    r["gap"] = r.score - r.molecule_id.map(top)
    first = r[r.place == 1].set_index("molecule_id")
    r["is_answer"] = [k in accepted.get(m, ()) for m, k in zip(r.molecule_id, r.key)]

    place = first_answer_place(r, accepted, "place")
    place_off = first_answer_place(r, accepted, "place_library_off")

    # the check against the reading of the default set
    check = None
    if check_against is not None and check_against.exists():
        c = pd.read_parquet(check_against)
        c = c[c.dataset == dataset]
        mine = place.reindex(c.index).astype(float)
        mine_off = place_off.reindex(c.index).astype(float)
        differ = c.index[mine.fillna(-1) != c.place_new_twins.fillna(-1)]
        same_off = (mine_off.fillna(-1) == c.place_new_nolib.fillna(-1)).sum()
        # the reading breaks an exact tie of library cosines among promoted candidates by the formula-only set's order,
        # the stage (and this order) by the default set's score: such a difference is allowed, any other stops the run
        tie = []
        for m in differ:
            p = r[(r.molecule_id == m) & r.promoted]
            a = p[p.is_answer]
            if len(a) and (p.library_cosine.isin(a.library_cosine) & ~p.is_answer).any():
                tie.append(m)
        check = {"reading": str(check_against), "molecules": int(len(c)), "same_place_library_on_twins_hidden": int(len(c) - len(differ)),
                 "same_place_library_off": int(same_off), "differ_by_an_exact_tie_of_library_cosines": tie,
                 "tie_rule": "the stage orders promoted candidates of equal library cosine by the set's score (score.order); the reading by "
                             "the formula-only set's order"}
        log(f"[{dataset}] the check: {len(c) - len(differ)} of {len(c)} molecules at the reading's place with the library on "
            f"({len(tie)} more differ by an exact tie of library cosines), {same_off} with it off")
        if len(differ) != len(tie) or same_off != len(c):
            raise SystemExit(f"[{dataset}] the order does not match the reading {check_against}: {check}")

    g = r[(r.place <= GUESSES) | r.is_answer].copy()
    log(f"[{dataset}] {len(g):,} guesses kept ({int((g.is_answer & (g.place > GUESSES)).sum())} answers past place {GUESSES})")

    # the candidates' annotation; and the answers among the candidates that the stage did not write (past its first KEEP)
    cand = pq.read_table(inp["candidates"] / "candidates.parquet", columns=CANDIDATE_COLUMNS + ["smiles", "formula_key", "formula_rank"]).to_pandas()
    cand_answer = cand[[k in accepted.get(m, ()) for m, k in zip(cand.molecule_id, cand.key)]]
    written = pd.MultiIndex.from_frame(r[["molecule_id", "key"]])
    beyond = cand_answer[~pd.MultiIndex.from_frame(cand_answer[["molecule_id", "key"]]).isin(written)]
    beyond = beyond[["molecule_id", "key", "smiles", "formula_key", "formula_rank"]].assign(scored=False, promoted=False, is_answer=True)
    g = pd.concat([g, beyond], ignore_index=True)
    log(f"[{dataset}] {beyond.molecule_id.nunique():,} molecules whose answer is a candidate past place {KEEP}")
    answer_is_candidate = set(cand_answer.molecule_id)
    g = g.merge(cand.drop(columns=["smiles", "formula_key", "formula_rank"]), on=["molecule_id", "key"], how="left", validate="one_to_one")
    flags = inp["record"]["config"]["annotation_flags"]
    g["annotated"] = g[flags].fillna(False).astype(bool).any(axis=1)
    g["np_flagged"] = annotation_kind.flagged({f: g[f].fillna(False).to_numpy() for f in annotation_kind.FLAGS}) & g.annotated
    g["obtainable"] = annotation_kind.obtainable(g.key.tolist(), annotation_kind.default_table()) & g.annotated

    # the prior split: the literature part (lambda * pop) and the rest (the class share, natural-product-likeness, npflag, npobt)
    w, w0 = combiner.resolve(weights_set), combiner.resolve(combiner.FORMULA_ONLY)
    without = r[r.scored].groupby("molecule_id").spectral.apply(lambda s: bool(s.isna().all()))  # the no-cosine rule: formula-only's lambda
    lam = np.where(g.molecule_id.map(without).to_numpy(bool), w0["lambda"], w["lambda"])
    g["literature"] = lam * S.pop(g.pmid_count.fillna(0), g.patent_count.fillna(0))
    g["class_prior"] = g.prior - g.literature

    # what was seen before
    g["formula_text"] = formulas(g.smiles.tolist())
    g["in_competition_train"] = g.key.isin(train_keys)
    for name in closeness.LISTS:
        g[f"ranker_{name}"] = g.key.isin(set(closeness.keys(name, TRAINING).molecule_key))
    g["n_reference"], g["reference_by_adduct"] = reference_counts(g.key.tolist())
    near = nearest_training(sorted(set(g.smiles)), processes)
    g = g.merge(near, on="smiles", how="left")
    log(f"[{dataset}] the guesses' facts in {time.time() - t0:.0f} s")

    # the closeness to the answer
    g["tanimoto_to_answer"] = tanimoto_to_answers(g, answer_smiles, processes)
    answer_formula_key = cand_answer.groupby("molecule_id").formula_key.first()
    ak = g.molecule_id.map(answer_formula_key)
    pf = g.molecule_id.map(pop.formula)
    g["same_formula_as_answer"] = np.where(ak.notna(), g.formula_key.astype("float64") == ak.astype("float64"), g.formula_text == pf)
    g = g.sort_values(["molecule_id", "place"]).reset_index(drop=True)

    # the queries
    spectra = pq.read_table(inp["spectra"]).to_pandas()
    spectra = spectra[spectra.molecule_id.isin(pop.index)].reset_index(drop=True)
    sp = spectra.groupby("molecule_id").agg(n_query_spectra=("spectrum_id", "size"),
                                             adducts=("adduct", lambda s: ", ".join(sorted(set(s)))),
                                             polarities=("ionization_mode", lambda s: ", ".join(sorted(set(s)))),
                                             instruments=("instrument_type", lambda s: ", ".join(sorted(set(map(str, s))))),
                                             precursor_mz=("precursor_mz", "first"))
    mols = pq.read_table(run / "molecules.parquet").to_pandas().set_index("molecule_id")
    q = pd.DataFrame(index=pop.index)
    q.index.name = "molecule_id"
    q["answer_key"] = [", ".join(sorted(accepted.get(m, ()))) for m in q.index]
    q["answer_smiles"] = pop.primary_answer_smiles
    q["answer_formula"] = pop.formula
    q["exact_mass"] = pop.exact_mass
    q["mass_band"] = pop.mass_band
    q["place"] = place.reindex(q.index)
    q["place_library_off"] = place_off.reindex(q.index)
    q["n_candidates"] = mols.n_candidates.reindex(q.index)
    q["n_promoted"] = r.groupby("molecule_id").promoted.sum().reindex(q.index).fillna(0).astype(int)
    q["isomer_status"] = mols.isomer_status.reindex(q.index)
    q["stage_status"] = mols.status.reindex(q.index)
    q["answer_is_candidate"] = q.index.isin(answer_is_candidate)
    q["status"] = np.select([q.place == 1, q.place <= GUESSES, q.place > GUESSES, q.answer_is_candidate, q.n_candidates.fillna(0) > 0],
                            ["place 1", "places 2 to 25", "past place 25", f"past place {KEEP}", "answer not a candidate"], "no candidates")
    q["first_key"] = first.key.reindex(q.index)
    q["first_score"] = first.score.reindex(q.index)
    best = r[r.is_answer].sort_values("place").groupby("molecule_id").first()
    q["answer_score"] = best.score.reindex(q.index)
    q["answer_gap"] = best.gap.reindex(q.index)  # how far the answer's score stands behind the molecule's highest score
    q["answer_share"] = best.share.reindex(q.index)
    q["fold"] = pop.fold.astype(str)
    q["development"] = pop.fold.astype(str) != "external_check"
    q["trained_on"] = (pop.in_cleaned_reference.astype(bool) & ~pop.in_legacy_tier1.astype(bool) & ~pop.in_legacy_tier2.astype(bool))
    q["no_reference_left"] = pop.n_target_references_surviving.fillna(0) == 0
    q["n_target_references_surviving"] = pop.n_target_references_surviving
    q["pubchem_only"] = pop.pubchem_only.astype("boolean")
    q["in_competition_train"] = pop.in_competition_train.astype("boolean")
    q["structure_availability"] = pop.structure_availability
    q["source_studies"] = pop.source_studies
    q = q.join(sp)
    q = q.reset_index()

    # GLACIER's simulations of the guesses
    sims = simulated.store_lookup(inp["stores"], set(g.smiles), log=log)
    simt = pd.DataFrame({"smiles": list(sims), "mz": [v[0].tolist() for v in sims.values()], "intensity": [v[1].tolist() for v in sims.values()]})
    g["has_simulation"] = g.smiles.isin(sims)
    log(f"[{dataset}] GLACIER's simulations of {len(sims):,} of {g.smiles.nunique():,} guess structures")

    hide = pd.read_parquet(inp["hide"])
    hide = hide[hide.molecule_id.isin(pop.index)].reset_index(drop=True)

    with lock(out):
        out.mkdir(parents=True, exist_ok=True)
        (out / "record.json").unlink(missing_ok=True)
        q.to_parquet(out / "queries.parquet", index=False)
        g.to_parquet(out / "guesses.parquet", index=False)
        spectra.to_parquet(out / "spectra.parquet", index=False)
        simt.to_parquet(out / "simulations.parquet", index=False)
        hide.to_parquet(out / "hide.parquet", index=False)
        record = {
            "what": "the tables of the query dashboard for one dataset (pipeline/dashboard/prepare.py)",
            "dataset": dataset, "weights_set": weights_set, "view": "up_to_3_spectra", "order": ORDER_RULE, "cutoff": inp["cutoff"],
            "share": f"exp(score) over the sum of exp(score) over the molecule's candidates the stage wrote (its first {KEEP} with the library off)",
            "gap": "the score less the molecule's highest score",
            "unscored": f"a candidate past the stage's first {KEEP} with the library off: a promoted one (from the twins run) or an answer (from the candidates); the default set's score was not written",
            "prior_split": {"literature": "lambda * (log1p(pmid_count) + log1p(patent_count)); formula-only's lambda for a molecule without a ranker cosine",
                            "class_prior": "the prior less the literature part: the class share, natural-product-likeness's share, npflag and npobt",
                            "lambda": w["lambda"], "lambda_without_cosine": w0["lambda"]},
            "fragment": "the stage's fragment column: f * frag + l * loss (the two are not written apart)",
            "inputs": {"run": str(run), "candidates": str(inp["candidates"]), "twins_run": str(inp["twins"]), "hide": str(inp["hide"]),
                       "spectra": str(inp["spectra"]), "stores": [str(s) for s in inp["stores"]], "reference": str(REFERENCE),
                       "training": str(TRAINING), "obtainable": str(annotation_kind.default_table()),
                       "evaluation": str(INPUTS / "evaluation")},
            "check": check,
            "counts": {"queries": int(len(q)), "guesses": int(len(g)), "candidates": int(len(r)), "promoted": int(r.promoted.sum()),
                       "answers_past_place_25": int((g.is_answer & (g.place > GUESSES)).sum()), "query_spectra": int(len(spectra)),
                       "simulations": int(len(simt)), "hidden_reference_spectra": int(len(hide)),
                       "by_status": {k: int(v) for k, v in q.status.value_counts().items()}},
            "git_commit": git_commit(), "seconds": round(time.time() - t0, 1), "date": time.strftime("%Y-%m-%d %H:%M"),
        }
        (out / "record.json").write_text(json.dumps(record, indent=1) + "\n")
    log(f"[{dataset}] written to {out} in {time.time() - t0:.0f} s")
    return record


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("datasets", nargs="*", help="the datasets to prepare (default: every one in the inputs file)")
    ap.add_argument("--inputs", default=str(DEFAULT_INPUTS), help="the runs to read, one per dataset (JSON)")
    ap.add_argument("--processes", type=int, default=PROCESSES)
    a = ap.parse_args()
    cfg = json.loads(Path(a.inputs).read_text())
    names = a.datasets or list(cfg["runs"])
    unknown = [d for d in names if d not in cfg["runs"]]
    if unknown:
        raise SystemExit(f"no run named for {unknown} in {a.inputs}")
    if not (TRAINING / "measured.npy").exists():
        raise SystemExit(f"{TRAINING} holds no training lists: run pipeline/evaluation/answers_at_places_2_to_25/closeness.py --out {TRAINING}")
    log("the competition train file's keys")
    train = pq.read_table((main_checkout() or ROOT) / "data" / "competition" / "train.parquet", columns=["inchikey14"]).column("inchikey14")
    train_keys = set(train.unique().to_pylist())
    check = Path(cfg["check_against"]) if cfg.get("check_against") else None
    for d in names:
        prepare(d, Path(cfg["runs"][d]), cfg["weights_set"], check, train_keys, a.processes)


if __name__ == "__main__":
    main()
