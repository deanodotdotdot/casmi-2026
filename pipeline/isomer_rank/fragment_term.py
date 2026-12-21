"""The fragment evidence (the sets ranker-fragments and ranker-fragments-analogues): how well each candidate's own bond-cut fragments explain the query's peaks,
against the other likely isomers of its formula (pipeline/results/isomer_rank/fragment_probe.md; the machinery is fragments.py, the
archive's frag2 ported).

Two scorers of the ranking stage (pipeline/docs/ranking-stage-decoupled.md, section 3), each zero outside the
shortlist; the set ranker-fragments adds them to the ranker's score (ranker-fragments-analogues adds analogue_term's too):

    score(c) = ranker score(c) + f * frag(c) + l * loss(c)

  scope     the shortlist (shortlist.py): each molecule's first SCOPE candidates in the ranker's order with the library
            off, the candidates that hold nearly all of the ranker's probability. Only they are fragmented.
  pi(c)     the centring weight, by the set's centring (shortlist.CENTRINGS): `probability`, the candidate's
            probability under the ranker's score, a softmax over the molecule's shortlist (the shipped fragment sets');
            or `equal`, the same for every shortlisted candidate (the design's). An input of the scorer
            (shortlist.centring_weights).
  E[c, p]   the best explanation weight of query peak p by c's fragments (fragments.explain: 1, 0.5 or 0).
  frag(c)   the mean over the molecule's usable spectra of  sum_p w_p log((EPS + E[c, p]) / (EPS + Ebar(p))),  w_p the
            peak's weight (sqrt intensity, summing to 1 over the spectrum's kept peaks) and Ebar(p) the pi-weighted mean
            of E[., p] over the scope's candidates of c's formula. It is a likelihood ratio of the peaks given c against
            given its formula's isomers (its likely ones under the probability centring): a peak every isomer explains
            counts 0, a peak c alone explains counts for it, a peak its isomers explain and it cannot counts against it.
            Its pi-weighted mean over a formula is about 0, so it moves probability between the isomers of a formula,
            which the formula term cannot separate, rather than between formulas, which the formula term already
            weighs. The centring changes it by a constant over the scope's candidates of a formula, and so changes no
            order among them (a candidate of the formula beyond the scope has 0 and does not move).
  loss(c)   sum over the diagnostic losses (fragments.LOSSES) of their observed strength (the largest over the molecule's
            usable spectra) times (c can lose it - the pi-weighted share of c's formula in the scope that can). Two of
            the archive's observations are left out: the NH3 loss of an [M+NH4]+ spectrum and the HCOOH loss of an
            [M+CH2O2-H]- spectrum, which the adduct itself makes (fragments.py, "Archive behaviour").
  zero      outside the scope; for a candidate whose SMILES RDKit cannot read; and for every candidate of a molecule
            without a usable spectrum (fragments.spectrum_of gives None for each).

A set's evidence weights are fitted together offline with the ranker's score as a fixed offset (fit.py --fit fragments,
under the set's centring), so the ranker's order, the scope and pi are those of the `ranker` set's weights in force.
Every evidence term reads the ranker's score alone (through the shortlist, and through pi under the probability
centring), never another term's weight: a term is added or taken away without the others moving.
"""
from __future__ import annotations

import time

import numpy as np

from clean.adducts import norm_adduct
from pipeline.isomer_rank import fragments as F
from pipeline.isomer_rank.shortlist import PROBABILITY, molecule_centre, probabilities  # noqa: F401 (probabilities: the tests' and probes' name for it here)

EPS = 0.2  # the smoothing of the likelihood ratio (the probe read 0.05 and 0.2: level)
SCOPE = 100  # candidates per molecule fragmented
ADDUCT_LOSSES = {"[M+NH4]+": "NH3", "[M+CH2O2-H]-": "HCOOH"}  # losses the adduct itself makes: never observed evidence
RULE = ("score = the ranker's score + f * frag + l * loss over each molecule's first SCOPE candidates by the ranker (library off); frag the mean over usable "
        "spectra of sum_p w_p log((EPS + E[c,p]) / (EPS + the centring-weighted mean of E over c's formula in the scope)); loss the "
        "observed losses' strength times (can lose - that weighted share); zero outside the scope; the centring weights: the set's centring "
        "(probability: the ranker's probabilities over the shortlist; equal: the same for every shortlisted candidate)")


def prepared(spectra, rules_v2: bool = False) -> list:
    """A molecule's spectra as (fragments.Spectrum, canonical adduct), from (mz, intensity, precursor_mz, adduct)
    tuples; a spectrum fragments.spectrum_of cannot use is left out."""
    out = []
    for mz, it, precursor, adduct in spectra:
        a = norm_adduct(adduct) if adduct is not None else None
        sp = F.spectrum_of(np.asarray(mz, np.float64), np.asarray(it, np.float64), precursor, a, rules_v2=rules_v2)
        if sp is not None:
            out.append((sp, a))
    return out


def molecule_terms(centre: np.ndarray, formula_key: np.ndarray, structs: list, spectra: list, eps: float = EPS, water: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """(frag, loss) of one molecule's shortlisted candidates: `centre` their centring weights (positive;
    shortlist.molecule_centre: their shortlist probabilities, or ones), `formula_key` their formulas, `structs`
    fragments.structure of each (None: unreadable), `spectra` the molecule's prepared spectra."""
    n = len(centre)
    frag, loss = np.zeros(n), np.zeros(n)
    valid = np.array([s is not None for s in structs], bool)
    if n == 0 or not spectra or not valid.any():
        return frag, loss
    pi = np.asarray(centre, np.float64)
    fk = np.asarray(formula_key)
    groups = []
    for k in np.unique(fk):
        v = np.flatnonzero((fk == k) & valid)
        if len(v):
            groups.append((v, pi[v] / pi[v].sum()))
    tables: dict = {}
    for sp, _ in spectra:
        E = F.explain(structs, sp, tables, water)  # water: the water rule of fragments.ion_table (0: off)
        logE = np.log(eps + E)
        for v, wv in groups:
            frag[v] += (logE[v] - np.log(eps + wv @ E[v])) @ sp.w
    frag /= len(spectra)
    strength = np.zeros(len(F.LOSS_NAMES))
    for sp, adduct in spectra:
        st = F.loss_strengths(sp).copy()
        drop = ADDUCT_LOSSES.get(adduct)
        if drop is not None:
            st[F.LOSS_NAMES.index(drop)] = 0.0
        strength = np.maximum(strength, st)
    can = F.can_lose(structs).astype(np.float64)
    for v, wv in groups:
        loss[v] = (can[v] - wv @ can[v]) @ strength
    return frag, loss


def terms(mol: np.ndarray, rows: np.ndarray, centre: np.ndarray, formula_key: np.ndarray, smiles_of, spectra_of, n_scope: int = SCOPE,
          eps: float = EPS, processes: int = 1, log=print, water: int = 0, rules_v2: bool = False) -> tuple[np.ndarray, np.ndarray, dict]:
    """The scorers frag and loss: one value per row of `mol` (zero outside the shortlist) and the counts. `water` is the
    water rule of fragments.ion_table (a fragment's ions less up to that many waters; 0: off, the terms as they were). `rows` is the
    shortlist (sorted rows, shortlist.rows), `centre` the centring weight of each of its rows (shortlist.
    centring_weights), `n_scope` the shortlist's size (for the record); `smiles_of(rows)` gives the SMILES of the
    given sorted rows, `spectra_of(molecule code)` the molecule's (mz, intensity, precursor_mz, adduct) tuples."""
    t0 = time.time()
    mol = np.asarray(mol, np.int64)
    rows = np.asarray(rows, np.int64)
    centre = np.asarray(centre, np.float64)
    smiles = list(smiles_of(rows))
    distinct = sorted(set(smiles))
    structs_of = dict(zip(distinct, F.structures(distinct, processes=processes, rules_v2=rules_v2)))
    t1 = time.time()
    frag, loss = np.zeros(len(mol)), np.zeros(len(mol))
    m_of = mol[rows]
    bounds = np.flatnonzero(np.r_[True, m_of[1:] != m_of[:-1], True]) if len(rows) else np.zeros(1, np.int64)
    no_spectrum = 0
    for i in range(len(bounds) - 1):
        r = rows[bounds[i]:bounds[i + 1]]
        sp = prepared(spectra_of(int(mol[r[0]])), rules_v2=rules_v2)
        no_spectrum += not sp
        f, lo = molecule_terms(centre[bounds[i]:bounds[i + 1]], np.asarray(formula_key)[r], [structs_of[smiles[j]] for j in range(bounds[i], bounds[i + 1])], sp, eps, water)
        frag[r], loss[r] = f, lo
    info = {"rule": RULE, **({"water_rule": int(water)} if water else {}), **({"rules_v2": True} if rules_v2 else {}), "eps": eps, "scope": n_scope, "scope_rows": int(len(rows)), "structures": len(distinct),
            "unreadable_structures": int(sum(s is None for s in structs_of.values())), "molecules": int(len(bounds) - 1),
            "molecules_without_a_usable_spectrum": int(no_spectrum), "adduct_losses_left_out": ADDUCT_LOSSES,
            "seconds": {"structures": round(t1 - t0, 1), "terms": round(time.time() - t1, 1)}}
    log(f"  fragments: {len(rows):,} scope candidates of {info['molecules']:,} molecules, {len(distinct):,} structures "
        f"({info['seconds']['structures']} s), terms ({info['seconds']['terms']} s)")
    return frag, loss, info


def run_scorers(rec: dict) -> list[str]:
    """The scorers a stage record's run computed: ranked/v4 names them; an earlier record's tier says which (0 the
    formula fit; 1 and the ranker's cosine, and GLACIER's when its record holds the term; 2 and frag and loss; 3 and
    ana)."""
    c = rec["config"]
    if (c.get("configuration") or {}).get("scorers") is not None and "tier" not in c:
        return list(c["configuration"]["scorers"])
    tier = c.get("tier")
    out = ["formula"] + (["cosine"] if tier >= 1 else []) + (["glacier"] if c.get("simulated") else [])
    return out + (["frag", "loss"] if tier >= 2 else []) + (["ana"] if tier == 3 else [])


def check_ranker_run(rec: dict, where, n_scope: int = SCOPE) -> None:
    """Refuse a stage record that is not what the evidence terms and their fit read: a run of the ranker's weights
    alone (the formula fit and the ranker's cosine: the set `ranker`) with the library off, keeping at least `n_scope`
    candidates. GLACIER's term is refused: the evidence weights are fitted on the ranker's score without it, and the
    stage adds the terms to that score."""
    scorers = run_scorers(rec)
    if "glacier" in scorers:
        raise ValueError(f"{where}: this run carries GLACIER's term, and the evidence terms are computed from the ranker's score without it; "
                         "run the stage with --weights ranker")
    if scorers != ["formula", "cosine"] or rec["input"]["reference"] is not None or rec["config"]["keep"] < n_scope:
        raise ValueError(f"{where}: an evidence term's table needs a run of the ranker's weights (--weights ranker) with the library off that keeps "
                         f"at least {n_scope} candidates")


def table(ranked_dir, spectra, n_scope: int = SCOPE, eps: float = EPS, processes: int = 1, log=print, centring: str = PROBABILITY):
    """The terms of a dev reading, for the fit (fit.py --fit fragments): (molecule_id, key, frag,
    loss, centring) of each molecule's first `n_scope` candidates of a stage run of the ranker's weights with the library off and
    without GLACIER's term (its ranked.parquet in rank order, so the scope and the ranker's scores the stage itself would use),
    with the spectra its chain read, centred by `centring` (shortlist.CENTRINGS; the column `centring` names it). The stage
    computes the same terms over the same rows (fragment_term.terms); pipeline/tests hold the two equal."""
    import json
    from pathlib import Path

    import pandas as pd
    import pyarrow.parquet as pq

    from pipeline.isomer_rank.shortlist import check_centring
    from pipeline.isomer_rank.stage import read_spectra
    from pipeline.spectra import resolve
    check_centring(centring)
    ranked_dir = Path(ranked_dir)
    rec = json.loads((ranked_dir / "record.json").read_text())
    check_ranker_run(rec, ranked_dir, n_scope)
    spectra = resolve(spectra)  # the spectra step's directory, or the cleaned file itself
    r = pq.read_table(ranked_dir / "ranked.parquet", columns=["molecule_id", "rank", "key", "smiles", "formula_key", "score"],
                      filters=[("rank", "<=", n_scope)]).to_pandas()
    molecules = sorted(r.molecule_id.unique())
    spec = read_spectra(spectra, molecules, ranker_columns=True)
    off = spec["off"]
    of_mol: dict = {}
    for i, m in enumerate(spec["mol"]):
        of_mol.setdefault(int(m), []).append(i)
    t0 = time.time()
    distinct = sorted(r.smiles.unique())
    structs_of = dict(zip(distinct, F.structures(distinct, processes=processes)))
    t1 = time.time()
    frames = []
    for i, (m, g) in enumerate(r.groupby("molecule_id", sort=True)):
        sp = prepared([(spec["mz"][off[j]:off[j + 1]], spec["it"][off[j]:off[j + 1]], spec["precursor"][j], spec["adduct"][j]) for j in of_mol.get(i, [])])
        g = g.sort_values("rank")
        frag, loss = molecule_terms(molecule_centre(g.score.to_numpy(np.float64), centring), g.formula_key.to_numpy(), [structs_of[s] for s in g.smiles], sp, eps)
        frames.append(pd.DataFrame({"molecule_id": m, "key": g.key.to_numpy(), "frag": frag, "loss": loss, "centring": centring}))
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["molecule_id", "key", "frag", "loss", "centring"])
    log(f"  fragment terms of {ranked_dir}: {len(out):,} candidates of {len(molecules):,} molecules, {len(distinct):,} structures "
        f"({t1 - t0:.0f} s), terms ({time.time() - t1:.0f} s)")
    return out
