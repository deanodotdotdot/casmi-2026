"""The analogue evidence (the set ranker-fragments-analogues): how much each candidate resembles the library molecules whose spectra match the query under a
mass shift, its relatives, against the other likely isomers of its formula (pipeline/results/isomer_rank/
analogue_probe.md; the search is analogue.py, the archive's analogue scorer ported).

A scorer of the ranking stage (pipeline/docs/ranking-stage-decoupled.md, section 3), zero outside the shortlist;
the set ranker-fragments-analogues adds it, with the fragment scorers (fragment_term.py), to the ranker's score:

    score(c) = ranker score(c) + f * frag(c) + l * loss(c) + an * ana(c)

  scope      the shortlist (shortlist.py): each molecule's first SCOPE candidates in the ranker's order with the library
             off.
  pi(c)      the centring weight, by the set's centring (shortlist.CENTRINGS): `probability`, the candidate's
             probability under the ranker's score, a softmax over the shortlist (the shipped set's); or `equal`, the
             same for every shortlisted candidate. An input of the scorer (shortlist.centring_weights). The term reads
             no other term's weight, as the fragment terms do.
  analogues  analogue.py's search over every query spectrum of the molecule: per library molecule j its best reference
             spectrum by the entropy similarity s_j, under any mass shift within 200 Da, at least 4 matched peaks; the
             100 best. On the test every reference spectrum is visible; a dev reading hides the molecule's own (its
             hide file), as the hidden test's molecules mostly have none.
  T[c, j]    the Tanimoto of c and j (Morgan, radius 2, 2,048 bits); 1 when c's key is j's: the library table's SMILES
             and the candidate's may be different tautomers of one key (analogue.py, "Structures").
  K(c)       max_j s_j^3 T[c, j]: the closest relative, weighed by how well its spectrum matches (the archive's
             analogue_ap with the entropy similarity, the form the probe read best on the molecules like the board's).
  ana(c)     log((EPS + K(c)) / (EPS + Kbar(c))), Kbar the pi-weighted mean of K over the scope's candidates of c's
             formula: a ratio against the formula's isomers, as fragment_term's frag. The centring changes it by a
             constant within a formula.
  zero       outside the scope, for a candidate whose SMILES RDKit cannot read, and for every candidate of a molecule
             without an analogue.

f, l and an are fitted together offline (fit.py --fit fragments, under the set's centring).

The form of the term (17 November 2026; pipeline/results/isomer_rank/analogue_variants.md). A set may name another
form of K (its constant `analogue_form`, read by combiner.configure; FORM_KEYS). Without it, or with the shipped form
(SHIPPED_FORM), K is computed as above, value for value. The knobs:

  substructure  k > 0: for each of the molecule's first k analogues (best first, pooled over the polarities) whose
                spectrum is shifted (|shift| > analogue.ZERO_DA), T[c, j] = 1 when the candidate contains the analogue
                as a substructure (a positive shift: the unknown is heavier) or the analogue contains the candidate (a
                negative shift); RDKit's HasSubstructMatch on the candidate's SMILES and the library molecule's
                (analogue.Structures' smiles). 0: off.
  pool          how K pools s^3 T over the analogues: `max` (the shipped term) or `topN` (N in 2..9), the mean of the N
                largest values, missing values counting 0.
  modes         `pooled` (the shipped term: one list over every query spectrum) or `mean`: K computed on each
                polarity's own list of analogues (positive and negative query spectra apart, N_ANALOGUES each) and
                averaged over the polarities that have analogues; the substructure relation is read on the pooled list's
                first k, as above.
"""
from __future__ import annotations

import time

import numpy as np

from pipeline.isomer_rank import analogue as A
from pipeline.isomer_rank.fragment_term import SCOPE
from pipeline.isomer_rank.shortlist import PROBABILITY, molecule_centre, probabilities  # noqa: F401 (probabilities: the tests' name for it here)

EPS = 0.05
POWER = 3
SHIPPED_FORM = {"substructure": 0, "pool": "max", "modes": "pooled"}
FORM_KEYS = tuple(SHIPPED_FORM)
MODES = ("pooled", "mean")


def check_form(form) -> dict | None:
    """A set's `analogue_form` checked: None for the shipped form (or none named), else the full form (SHIPPED_FORM's
    keys, each given or the shipped value). Refused: an unknown knob or value."""
    if form is None:
        return None
    if not isinstance(form, dict) or set(form) - set(FORM_KEYS):
        raise ValueError(f"analogue_form {form!r}: a mapping of {', '.join(FORM_KEYS)}")
    f = {**SHIPPED_FORM, **form}
    sub, pool, modes = f["substructure"], f["pool"], f["modes"]
    if not isinstance(sub, int) or isinstance(sub, bool) or not 0 <= sub <= A.N_ANALOGUES:
        raise ValueError(f"analogue_form substructure {sub!r}: an integer from 0 to {A.N_ANALOGUES}")
    if not (pool == "max" or (isinstance(pool, str) and pool.startswith("top") and pool[3:].isdigit() and 2 <= int(pool[3:]) <= 9)):
        raise ValueError(f"analogue_form pool {pool!r}: max or topN (N from 2 to 9)")
    if modes not in MODES:
        raise ValueError(f"analogue_form modes {modes!r}: one of {MODES}")
    return None if f == SHIPPED_FORM else f


def _mol(smiles):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    return Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles else None


def substructure_relation(cand_mols: list, analogue_mols: list, shift: np.ndarray) -> np.ndarray:
    """(n candidates, m analogues) bool: for an analogue shifted up (shift > ZERO_DA: the unknown is heavier) the
    candidate contains it as a substructure; shifted down, it contains the candidate; zero shift (or an unreadable
    structure), False."""
    out = np.zeros((len(cand_mols), len(analogue_mols)), bool)
    for j, (am, sh) in enumerate(zip(analogue_mols, np.asarray(shift, np.float64))):
        if am is None or abs(sh) <= A.ZERO_DA:
            continue
        for i, cm in enumerate(cand_mols):
            if cm is not None:
                out[i, j] = cm.HasSubstructMatch(am) if sh > 0 else am.HasSubstructMatch(cm)
    return out


def _pooled(vals: np.ndarray, pool: str) -> np.ndarray:
    if pool == "max":
        return vals.max(1)
    k = int(pool[3:])
    part = -np.sort(-vals, axis=1)[:, :k]
    return np.pad(part, ((0, 0), (0, k - part.shape[1]))).mean(1)


def form_K(form: dict, cf: np.ndarray, keys: np.ndarray, lists: list, sub_keys: list, sub: np.ndarray) -> np.ndarray:
    """K of the candidates (packed fingerprints cf, keys) under `form` over each list of `lists`
    ((Analogues, their packed fingerprints)), averaged over the lists that hold an analogue (`modes` mean: one list
    per polarity; pooled: the one list). `sub` is the substructure relation to the analogues `sub_keys`."""
    at = {k: i for i, k in enumerate(sub_keys)}
    out, used = np.zeros(len(keys)), 0
    for an, afp in lists:
        if len(an) == 0:
            continue
        T = A.tanimoto(cf, afp)
        for j, k in enumerate(an.key):
            if k in at:
                T[:, j] = np.where(sub[:, at[k]], 1.0, T[:, j])
        T = np.where(np.asarray(keys, object)[:, None] == np.asarray(an.key, object)[None, :], 1.0, T)
        out += _pooled(T * np.asarray(an.sim, np.float64)[None, :] ** POWER, form["pool"])
        used += 1
    return out / max(used, 1)
RULE = ("score = the ranker's score + f * frag + l * loss + an * ana over each molecule's first SCOPE candidates by the ranker (library off); ana = log((EPS + K) / "
        "(EPS + the centring-weighted mean of K over c's formula in the scope)), K = max over the analogues of s^3 * Tanimoto (1 for the same key); the "
        "centring weights: the set's centring (probability: the ranker's probabilities over the shortlist; equal: the same for every shortlisted candidate)")


def molecule_terms(centre: np.ndarray, formula_key: np.ndarray, keys: np.ndarray, fps: list, analogues, analogue_fps: np.ndarray,
                   eps: float = EPS, form: dict | None = None, smiles=None, analogue_smiles=None, by_mode=None) -> np.ndarray:
    """ana of one molecule's shortlisted candidates: `centre` their centring weights (positive;
    shortlist.molecule_centre: their shortlist probabilities, or ones), `keys` their competition keys, `fps` their
    fingerprints (None: unreadable), `analogues` the molecule's analogue.Analogues, `analogue_fps` theirs. Another
    `form` (check_form) also reads the candidates' `smiles` and the analogues' (`analogue_smiles`, per analogue of
    `analogues`), and with modes `mean` `by_mode`, [(Analogues, fingerprints)] of each polarity."""
    n = len(centre)
    out = np.zeros(n)
    valid = np.array([f is not None for f in fps], bool)
    if n == 0 or len(analogues) == 0 or not valid.any():
        return out
    cf = np.stack([f if f is not None else np.zeros(A.N_FP_BYTES, np.uint8) for f in fps])
    if form is None:
        T = A.tanimoto(cf, analogue_fps)
        T = np.where(np.asarray(keys, object)[:, None] == np.asarray(analogues.key, object)[None, :], 1.0, T)
        T[~valid] = 0.0
        K = (T * np.asarray(analogues.sim, np.float64)[None, :] ** POWER).max(1)
    else:
        k = min(form["substructure"], len(analogues))
        cand_mols = [_mol(x) if v else None for x, v in zip(smiles, valid)] if k else [None] * n
        sub = substructure_relation(cand_mols, [_mol(x) for x in list(analogue_smiles)[:k]], analogues.shift[:k]) if k else np.zeros((n, 0), bool)
        lists = [(analogues, analogue_fps)] if form["modes"] == "pooled" else list(by_mode)
        K = form_K(form, cf, keys, lists, list(analogues.key[:k]), sub)
        K[~valid] = 0.0
    pi = np.asarray(centre, np.float64)
    fk = np.asarray(formula_key)
    for k in np.unique(fk):
        v = np.flatnonzero((fk == k) & valid)
        if len(v):
            wv = pi[v] / pi[v].sum()
            out[v] = np.log(eps + K[v]) - np.log(eps + wv @ K[v])
    return out


def terms(mol: np.ndarray, rows: np.ndarray, centre: np.ndarray, formula_key: np.ndarray, keys, smiles_of, spectra_of, molecules: list,
          index, structures, hidden: dict | None = None, n_scope: int = SCOPE, eps: float = EPS, processes: int = 1, log=print,
          form: dict | None = None) -> tuple[np.ndarray, dict]:
    """The scorer ana: one value per row of `mol` (zero outside the shortlist) and the counts. `rows` is the shortlist
    (sorted rows, shortlist.rows), `centre` the centring weight of each of its rows (shortlist.centring_weights),
    `n_scope` its size (for the record); `keys` per row; `smiles_of(rows)` the SMILES of the given sorted rows;
    `spectra_of(code)` the molecule's analogue.query_spectra; `molecules` the ids by code; `index` an
    analogue.AnalogueIndex; `structures` an analogue.Structures; `hidden` {molecule_id: reference positions} it may not
    see (dev readings)."""
    t0 = time.time()
    mol = np.asarray(mol, np.int64)
    rows = np.asarray(rows, np.int64)
    centre = np.asarray(centre, np.float64)
    m_of = mol[rows]
    codes = np.unique(m_of)
    form = check_form(form)
    by_polarity = form is not None and form["modes"] == "mean"
    found = index.find({molecules[m]: spectra_of(int(m)) for m in codes}, hidden, processes=processes, by_polarity=by_polarity) if len(codes) else {}
    modes = None
    if by_polarity:
        modes = {m: v[1] for m, v in found.items()}
        found = {m: v[0] for m, v in found.items()}
    t1 = time.time()
    smiles = list(smiles_of(rows))
    fp_of = {s: A.fingerprint(s) for s in set(smiles)}
    out = np.zeros(len(mol))
    bounds = np.flatnonzero(np.r_[True, m_of[1:] != m_of[:-1], True]) if len(rows) else np.zeros(1, np.int64)
    keys = np.asarray(keys, object)
    with_analogues = 0
    for i in range(len(bounds) - 1):
        r = rows[bounds[i]:bounds[i + 1]]
        an = found.get(molecules[int(mol[r[0]])], A.Analogues.empty())
        with_analogues += len(an) > 0
        afp = structures.of(an.key)[0] if len(an) else np.zeros((0, A.N_FP_BYTES), np.uint8)
        extra = {}
        if form is not None:
            mid = molecules[int(mol[r[0]])]
            extra = {"form": form, "smiles": smiles[bounds[i]:bounds[i + 1]], "analogue_smiles": structures.smiles_of(an.key[:form["substructure"]])}
            if by_polarity:
                extra["by_mode"] = [(x, structures.of(x.key)[0] if len(x) else np.zeros((0, A.N_FP_BYTES), np.uint8)) for x in modes.get(mid, {}).values()]
        out[r] = molecule_terms(centre[bounds[i]:bounds[i + 1]], np.asarray(formula_key)[r], keys[r], [fp_of[smiles[j]] for j in range(bounds[i], bounds[i + 1])],
                                an, afp, eps, **extra)
    info = {"rule": RULE, "eps": eps, "power": POWER, "form": form or SHIPPED_FORM, "scope": n_scope, "scope_rows": int(len(rows)), "molecules": int(len(bounds) - 1),
            "molecules_with_analogues": int(with_analogues), "structures": len(fp_of), "unreadable_structures": int(sum(f is None for f in fp_of.values())),
            "hidden": None if hidden is None else {"molecules": len(hidden), "spectra": int(sum(len(v) for v in hidden.values()))},
            "seconds": {"search": round(t1 - t0, 1), "terms": round(time.time() - t1, 1)}}
    log(f"  analogues: {info['molecules_with_analogues']:,} of {info['molecules']:,} molecules with analogues ({info['seconds']['search']} s), "
        f"terms of {len(rows):,} scope candidates ({info['seconds']['terms']} s)")
    return out, info


def table(ranked_dir, spectra, reference, structures_path=None, hide=None, n_scope: int = SCOPE, eps: float = EPS, processes: int = 1, log=print,
          centring: str = PROBABILITY):
    """The term of a dev reading, for the fit (fit.py --fit fragments): (molecule_id, key, ana, centring) of
    each molecule's first `n_scope` candidates of a stage run of the ranker's weights with the library off and without GLACIER's term
    (its ranked.parquet in rank order: the scope and the ranker's scores the stage itself would use), the spectra its chain
    read, and the hide file of the reference spectra each molecule may not see, centred by `centring` (shortlist.CENTRINGS;
    the column `centring` names it). The stage computes the same term over the same rows (terms)."""
    import json
    from pathlib import Path

    import pandas as pd
    import pyarrow.parquet as pq

    from clean.adducts import norm_adduct
    from pipeline.isomer_rank.fragment_term import check_ranker_run
    from pipeline.isomer_rank.shortlist import check_centring
    from pipeline.spectra import resolve
    check_centring(centring)
    ranked_dir = Path(ranked_dir)
    rec = json.loads((ranked_dir / "record.json").read_text())
    check_ranker_run(rec, ranked_dir, n_scope)
    r = pq.read_table(ranked_dir / "ranked.parquet", columns=["molecule_id", "rank", "key", "smiles", "formula_key", "score"],
                      filters=[("rank", "<=", n_scope)]).to_pandas().sort_values(["molecule_id", "rank"])
    sp = pq.read_table(resolve(spectra), columns=["molecule_id", "ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct"]).to_pandas()
    sp = sp[sp.molecule_id.isin(set(r.molecule_id))]
    sp["adduct"] = [norm_adduct(x) for x in sp.adduct]
    index = reference if isinstance(reference, A.AnalogueIndex) else A.AnalogueIndex(reference, log=log)
    hidden = A.read_hide(hide, index.reference, molecules=set(r.molecule_id))[0] if hide is not None else None
    t0 = time.time()
    found = index.find(A.molecule_spectra(sp), hidden, processes=processes)
    structures = A.Structures(structures_path) if structures_path else A.Structures()
    fp_of = {s: A.fingerprint(s) for s in r.smiles.unique()}
    frames = []
    for m, g in r.groupby("molecule_id", sort=True):
        an = found.get(m, A.Analogues.empty())
        afp = structures.of(an.key)[0] if len(an) else np.zeros((0, A.N_FP_BYTES), np.uint8)
        ana = molecule_terms(molecule_centre(g.score.to_numpy(np.float64), centring), g.formula_key.to_numpy(), g.key.to_numpy(object), [fp_of[s] for s in g.smiles],
                             an, afp, eps)
        frames.append(pd.DataFrame({"molecule_id": m, "key": g.key.to_numpy(), "ana": ana, "centring": centring}))
    log(f"  analogue terms of {ranked_dir}: {len(r):,} candidates of {r.molecule_id.nunique():,} molecules ({time.time() - t0:.0f} s)")
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["molecule_id", "key", "ana", "centring"])
