"""The class-3 channel (results/rankers/class3/README.md, "The channel"): the generated candidates' features, the
channel's model, and the choice of the candidates the list takes.

Per molecule:
  1. relatives     the analogue search's best `relatives` library molecules (predict.scorers.analogue: the search the
                   re-ranker's analogue columns read, AnalogueScorer.find, reused through its cache when the variant runs
                   the analogue scorer), with their SMILES (the tier-A pool's: every library molecule is a tier-A row)
  2. candidates    predict.class3.generate.Generator.candidates on them at the molecule's consensus neutral mass, one per
                   canonical SMILES; at most `max_candidates` by the pre-order (fewest edits, best relative, fewest
                   products of its relative and edits, then SMILES), kept in SMILES order
  3. features      FEATURES below, from the molecule's spectra, its analogues and the candidates themselves: nothing reads a
                   pool row. base_features (RDKit and numpy) and ranker_columns (the ranker's structure encoder), so that
                   the table builder can run the first in worker processes without torch
  4. the model     a gradient-boosted tree export (predict.rerank.TreeModel, binary:logistic) fitted on tier 2 under its
                   class-3 condition (rankers/class3/fit.py): P(the candidate is the answer)
  5. the choice    select: the candidates by P descending (ties by SMILES), those at or above the variant's threshold,
                   keyed by the scorer's metric key (computed here, for these only): one per key, none without one, none
                   that is a pool row the run may propose (its metric key or InChIKey first block a pool row's key at its
                   own mass, the run's forbidden keys excluded), at most len(slots). A molecule with a library hit whose
                   mean cosine reaches the merge's cutoff is left alone when `gate_library`
  6. the list      predict.merge.channel_list: the chosen at the variant's slots of the pool's list (channel_insert), one
                   guess per metric key, the cut at 25

The features (per candidate c; analogue j with modified cosine c_j, entropy similarity e_j and Tanimoto T_cj, the
analogue scorer's arithmetic):
  n_prov, n_rel           the (relative, edits) provenances that make c and the distinct relatives among them
  rel_rank, rel_sim, rel_cos   the best provenance relative's rank among the analogues (1 = best); the best entropy
                          similarity and modified cosine over c's relatives
  single, n_edits         whether one edit makes c from a relative, and the fewest edits that do
  products_min            the fewest products of one of c's (relative, edits): the site's specificity
  edit_prior              the training tier's rate of answers among the candidates of c's edit combination (the best over
                          its provenances; edit_prior()), smoothed towards the overall rate (rankers/class3/fit.py)
  ap, ap_ent, tan_max, n50   max_j T_cj c_j^3, max_j T_cj e_j^3, max_j T_cj, #{j: T_cj >= 0.5}
  tan_rel                 T between c and its best provenance relative
  rk_score                the contrastive ranker's adduct-weighted mean cosine of the molecule's spectra and c's structure
                          embedding (predict.merge.combine; embedded as tier-B rows are, rounded through float16);
                          rk_rank, rk_z, rk_gap: its rank, z and gap within the molecule's candidates
  fr_*                    frag2's fragment features of c among the molecule's candidates (predict.scorers.frag2's
                          molecule_features: explained, weighted, disc, cover_w, precision, llr, votes, and the
                          group-relative rank and gap of weighted and llr); its loss columns are left out (their table is
                          fitted on tier 2's answers)
  np, sa, np_rank         NP-likeness and the SA score of c (predict.scorers.poolprior), np's rank among the candidates
  n_cand, top_sim, n_spectra   the molecule's candidates (log1p), its best analogue's entropy similarity, its spectra

Two optional steps (results/rankers/class3_ab/README.md), each off unless the variant's class3 block asks for it, so that
every other variant's lists are unchanged:
  "isdb": true      ISDB relatives (predict/class3/isdb.py): the best K ISDB structures that are not measured analogues
                    join the relatives (provenance ranks 101 ...) and the analogue dict; the column isdb_only
  "glacier": true   GLACIER's simulations of the candidates compared with the molecule's [M+H]+-family spectra
                    (predict/class3/glacier.py): the columns gl_cos, gl_cos_max, gl_rank, gl_z, gl_gap
The model declares its features (its tree export's feature list, and the document's "features" when present): FEATURES,
then any of EXTRA in that order; a variant turns on exactly the steps its model reads.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from predict.class3.generate import Candidate, EditTable, Generator, Relative, inchikey14, is_pool_row, pool_rows_near

HERE = Path(__file__).resolve().parent
RELATIVES = 20  # analogues edited per molecule (a variant's class3 block may set `relatives`)
MAX_CANDIDATES = 300  # candidates scored per molecule, by the pre-order (`max_candidates`)
KEY_PREFIX = "c3:"  # a channel candidate's key in a served list: the prefix and its canonical SMILES (pool keys have no colon)
FR_COLUMNS = ("explained", "weighted", "disc", "cover_w", "precision", "llr", "votes", "weighted_rank", "weighted_gap", "llr_rank", "llr_gap")
FEATURES = ("n_prov", "n_rel", "rel_rank", "rel_sim", "rel_cos", "single", "n_edits", "products_min", "edit_prior", "ap", "ap_ent", "tan_max", "n50",
            "tan_rel", "rk_score", "rk_rank", "rk_z", "rk_gap", *(f"fr_{c}" for c in FR_COLUMNS), "np", "sa", "np_rank", "n_cand", "top_sim", "n_spectra")
COL = {c: i for i, c in enumerate(FEATURES)}
ISDB_COLUMNS = ("isdb_only",)  # predict.class3.isdb.FLAG
GLACIER_COLUMNS = ("gl_cos", "gl_cos_max", "gl_rank", "gl_z", "gl_gap")  # predict.class3.glacier.COLUMNS
EXTRA = ISDB_COLUMNS + GLACIER_COLUMNS  # the optional columns a model may declare after FEATURES, in this order
ALL_COLUMNS = FEATURES + EXTRA  # the full table's columns (rankers/class3_ab/tables.py)


def relatives_of(analogues: dict, smiles_of, n: int = RELATIVES) -> list[Relative]:
    """The first `n` analogues (best first) with a SMILES, as Relative (rank = their rank among all the analogues)."""
    out = []
    for r, (k, v) in enumerate(analogues.items()):
        if len(out) >= n:
            break
        s = smiles_of(k)
        if s:
            out.append(Relative(k, s, r + 1, float(v[0]), float(v[1])))
    return out


def preorder(cands: list[Candidate], n: int = MAX_CANDIDATES) -> list[Candidate]:
    """At most `n` candidates by (fewest edits, best relative rank, fewest products, SMILES), returned in SMILES order."""
    def key(c: Candidate):
        return (min(len(p[2]) for p in c.provenance), min(p[0] for p in c.provenance), min(p[3] for p in c.provenance), c.smiles)
    keep = sorted(cands, key=key)[:n]
    return sorted(keep, key=lambda c: c.smiles)


def all_relatives(analogues: dict, smiles_of, n: int = RELATIVES, isdb_rels=()) -> list[Relative]:
    """The generator's relatives: relatives_of on the measured analogues, then the ISDB relatives (predict.class3.isdb)."""
    rels = relatives_of(analogues, smiles_of, n)
    if isdb_rels:
        from predict.class3.isdb import as_relatives
        rels += as_relatives(isdb_rels)
    return rels


def make_candidates(gen: Generator, analogues: dict, smiles_of, mass: float, relatives: int = RELATIVES, pairs: bool = True,
                    max_candidates: int = MAX_CANDIDATES, isdb_rels=()) -> list[Candidate]:
    """Steps 1 and 2 of the module's doc for one molecule (Channel.candidates and the table builders' workers)."""
    return preorder(gen.candidates(mass, all_relatives(analogues, smiles_of, relatives, isdb_rels), pairs), max_candidates)


def candidate_features(cands: list[Candidate], analogues: dict, structures, rows, n_spectra: int, isdb_rels=()) -> tuple[np.ndarray, np.ndarray]:
    """(base_features, the isdb_only column) of one molecule's candidates: without ISDB relatives base_features itself;
    with them, on the analogue dict with the ISDB relatives appended and the structure table extended by their
    fingerprints (predict.class3.isdb). Serving (Channel.features) and the table builders call this one function."""
    if not isdb_rels:
        return base_features(cands, analogues, structures, rows, n_spectra), np.zeros(len(cands))
    from predict.class3 import isdb
    X = base_features(cands, isdb.analogue_dict(analogues, isdb_rels), isdb.structures_for(structures, isdb_rels), rows, n_spectra)
    return X, isdb.flag_column(cands, isdb_rels)


def model_matrix(features: tuple, X: np.ndarray, flag: np.ndarray | None = None, gl: np.ndarray | None = None) -> np.ndarray:
    """The columns a model reads (`features`: FEATURES, then any of EXTRA), from the base matrix X (FEATURES), the
    isdb_only column and the GLACIER columns. A model of FEATURES alone gets X itself."""
    if tuple(features) == FEATURES:
        return X
    cols = {"isdb_only": flag}
    if gl is not None:
        cols.update({c: gl[:, j] for j, c in enumerate(GLACIER_COLUMNS)})
    parts = [X]
    for c in features[len(FEATURES):]:
        if cols.get(c) is None:
            raise ValueError(f"the channel model reads {c}, which this channel does not compute")
        parts.append(np.asarray(cols[c], np.float64).reshape(-1, 1))
    return np.hstack(parts)


def combo_label(names) -> str:
    """An edit combination's label in the edit prior's table: its edits' names, sorted, joined by " + "."""
    return " + ".join(sorted(names))


def edit_prior(cands: list[Candidate], prior: dict, default: float) -> np.ndarray:
    """(n,) the edit prior of each candidate: the best rate over its provenances' combinations (`default` for one the
    table lacks)."""
    return np.array([max(prior.get(combo_label(p[2]), default) for p in c.provenance) for c in cands], np.float64)


def within(v: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(rank, z, gap) within one molecule's candidates (predict.scorers.poolprior.within_list: order-independent)."""
    from predict.scorers.poolprior import within_list
    return within_list(v)


def base_features(cands: list[Candidate], analogues: dict, structures, rows, n_spectra: int) -> np.ndarray:
    """(len(cands), len(FEATURES)) with every column but edit_prior and the rk_ columns (NaN there; set by edit_prior and
    ranker_columns) for one molecule's candidates in SMILES order. `structures` is the analogue scorer's fingerprint table
    (predict.scorers.analogue.Structures), `rows` the molecule's cleaned spectra (test.parquet's schema)."""
    from predict.scorers import frag2 as F2
    from predict.scorers.analogue import P, fingerprint, tanimoto
    from predict.scorers.poolprior import structure_features
    n = len(cands)
    X = np.full((n, len(FEATURES)), np.nan)
    if n == 0:
        return X
    smiles = [c.smiles for c in cands]
    best_rel = []
    for i, c in enumerate(cands):
        prov = c.provenance
        rels = {p[1] for p in prov}
        best = min(p[0] for p in prov)
        X[i, COL["n_prov"]] = len({(p[0], p[2]) for p in prov})
        X[i, COL["n_rel"]] = len(rels)
        X[i, COL["rel_rank"]] = best
        X[i, COL["single"]] = float(any(len(p[2]) == 1 for p in prov))
        X[i, COL["n_edits"]] = min(len(p[2]) for p in prov)
        X[i, COL["products_min"]] = min(p[3] for p in prov)
        sims = [analogues[k] for k in sorted(rels) if k in analogues]
        X[i, COL["rel_sim"]] = max((s[0] for s in sims), default=np.nan)
        X[i, COL["rel_cos"]] = max((s[1] for s in sims), default=np.nan)
        best_rel.append(min(p[1] for p in prov if p[0] == best))
    akeys = [k for k in analogues if structures is not None and k in structures.row]
    fps = [fingerprint(s) for s in smiles]
    okf = np.array([f is not None for f in fps])
    if akeys and okf.any():
        A = np.stack([f for f in fps if f is not None])
        B = structures.fp[[structures.row[k] for k in akeys]]
        T = tanimoto(A, B)
        cos = np.clip(np.array([analogues[k][1] for k in akeys]), 0, None)
        ent = np.clip(np.array([analogues[k][2] for k in akeys]), 0, None)
        X[okf, COL["ap"]] = (T * cos ** P).max(axis=1)
        X[okf, COL["ap_ent"]] = (T * ent ** P).max(axis=1)
        X[okf, COL["tan_max"]] = T.max(axis=1)
        X[okf, COL["n50"]] = (T >= 0.5).sum(axis=1)
        apos = {k: j for j, k in enumerate(akeys)}
        for r_i, c_i in enumerate(np.flatnonzero(okf)):
            j = apos.get(best_rel[c_i])
            if j is not None:
                X[c_i, COL["tan_rel"]] = T[r_i, j]
    structs = [F2.structure(s) for s in smiles]
    fx = F2.molecule_features(structs, F2.spectra_of(rows))
    fcol = {c: i for i, c in enumerate(F2.COLUMNS)}
    for c in FR_COLUMNS:
        X[:, COL[f"fr_{c}"]] = fx[:, fcol[f"frag2_{c}"]]
    sf = np.array([structure_features(s)[:2] for s in smiles])
    X[:, COL["np"]], X[:, COL["sa"]] = sf[:, 0], sf[:, 1]
    X[:, COL["np_rank"]] = within(sf[:, 0])[0]
    X[:, COL["n_cand"]] = np.log1p(n)
    X[:, COL["top_sim"]] = max((float(v[0]) for v in analogues.values()), default=np.nan)
    X[:, COL["n_spectra"]] = n_spectra
    return X


def ranker_columns(X: np.ndarray, emb: np.ndarray, ok: np.ndarray, query) -> np.ndarray:
    """X with the rk_ columns from the candidates' structure embeddings (`emb`, `ok`: StructureEmbedder.embed) and the
    molecule's MoleculeQuery (its spectrum embeddings and adduct weights)."""
    from predict.merge import combine
    if len(X) and ok.any() and len(query.vectors):
        X[ok, COL["rk_score"]] = combine(query.vectors @ emb[ok].T, query.weights)
        X[:, COL["rk_rank"]], X[:, COL["rk_z"]], X[:, COL["rk_gap"]] = within(X[:, COL["rk_score"]])
    return X


class StructureEmbedder:
    """Structure embeddings of SMILES by the ranker's structure encoder, as predict.ranker.RankerScorer.embed_fingerprints
    computes tier-B rows' (Morgan count fingerprints, ranker.embed.embed_structures, rounded through float16); one call
    per molecule on both paths, so that the batches are the same."""

    def __init__(self, model, device: str = "cpu"):
        self.model, self.device = model, device

    def embed(self, smiles: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """((n, d) float32 embeddings, (n,) bool: the SMILES that fingerprinted); the others' rows are 0."""
        from ranker.embed import embed_structures
        from ranker.structures import FingerprintSet
        keys = [f"s{i}" for i in range(len(smiles))]
        fps = FingerprintSet.compute(keys, list(smiles), 1)
        ok = np.array([k in fps.index for k in keys], bool)
        out = np.zeros((len(smiles), self.model.spectrum_encoder.d_model), np.float32)
        if ok.any():
            v = embed_structures(self.model, fps, [k for k, o in zip(keys, ok) if o], device=self.device)
            out[ok] = v.astype(np.float16).astype(np.float32)
        return out, ok


class ChannelModel:
    """The channel's model JSON (rankers/class3/fit.py): the tree export (predict.rerank.TreeModel's format) under
    "trees", the edit prior's rates under "edit_prior" (combination label -> rate) and "edit_prior_default"."""

    def __init__(self, doc: dict):
        from predict.rerank import TreeModel
        self.doc = doc
        self.trees = TreeModel(doc["trees"])
        self.features = model_features(doc, self.trees.features)
        self.prior = dict(doc["edit_prior"])
        self.prior_default = float(doc["edit_prior_default"])

    @property
    def isdb(self) -> bool:
        return any(c in ISDB_COLUMNS for c in self.features)

    @property
    def glacier(self) -> bool:
        return any(c in GLACIER_COLUMNS for c in self.features)

    @classmethod
    def read(cls, path) -> "ChannelModel":
        p = Path(path)
        return cls(json.loads((p if p.is_absolute() else HERE.parent / p).read_text()))

    def proba(self, X: np.ndarray, cands: list[Candidate]) -> np.ndarray:
        """P of each candidate: X (the model's features, in its order: model_matrix) with its edit_prior column set from
        this model's table, through the trees."""
        if not len(X):
            return np.zeros(0)
        X = X.copy()
        X[:, COL["edit_prior"]] = edit_prior(cands, self.prior, self.prior_default)
        return self.trees.proba(X)


def model_features(doc: dict, tree_features) -> tuple:
    """A channel model's features: its tree export's, which must equal the document's "features" when present, start
    with FEATURES and continue with a subsequence of EXTRA (in EXTRA's order)."""
    feats = tuple(tree_features)
    if "features" in doc and tuple(doc["features"]) != feats:
        raise ValueError("the channel model's \"features\" are not its trees' features")
    rest = feats[len(FEATURES):]
    if feats[:len(FEATURES)] != FEATURES or list(rest) != [c for c in EXTRA if c in rest] or len(set(rest)) != len(rest):
        raise ValueError(f"the channel model's features must be predict.class3.channel.FEATURES followed by some of {EXTRA}, in that order")
    return feats


def ordered(cands: list[Candidate], proba: np.ndarray) -> list[tuple[Candidate, float]]:
    """The candidates by P descending, ties by SMILES."""
    o = sorted(range(len(cands)), key=lambda i: (-float(proba[i]), cands[i].smiles))
    return [(cands[i], float(proba[i])) for i in o]


def select(scored: list[tuple[Candidate, float]], threshold: float, n: int, pool_keys=frozenset(), forbidden=frozenset()) -> list[Candidate]:
    """At most `n` candidates of `scored` (best first) with P >= threshold: one per metric key, none without a key, none
    that is a pool row the run may propose (its metric key or InChIKey first block a pool row's key at the candidate's own
    mass, generate.is_pool_row on `pool_keys`, pool_rows_near's map, and not in `forbidden`)."""
    from predict.merge import metric_key
    out, seen = [], set()
    for c, p in scored:
        if len(out) >= n or p < threshold:
            break
        if c.key is None:
            c.key = metric_key(c.smiles)
        if c.key is None or c.key in seen:
            continue
        if c.inchikey14 is None:
            c.inchikey14 = inchikey14(c.smiles)
        if any(k not in forbidden and is_pool_row(k, c.mass, pool_keys) for k in (c.key, c.inchikey14)):
            continue
        seen.add(c.key)
        out.append(c)
    return out


def gated(hits: dict | None, cutoff: float) -> bool:
    """Whether a molecule's library hits hold one whose mean cosine reaches the cutoff (the merge's promoted leader)."""
    return bool(hits) and max(h.mean for h in hits.values()) >= cutoff


class Channel:
    """A variant's class-3 channel (its rerank block's `class3`): the model, the generator, the rule."""

    def __init__(self, cfg: dict, log=print):
        self.cfg = dict(cfg)
        self.model = ChannelModel.read(cfg["model"])
        self.slots = tuple(int(s) for s in cfg["slots"])
        if not self.slots or list(self.slots) != sorted(set(self.slots)) or self.slots[0] < 2:
            raise ValueError(f"class3 slots {self.slots}: ascending positions after the leader (>= 2)")
        self.threshold = float(cfg["threshold"])
        self.gate_library = bool(cfg.get("gate_library", True))
        self.relatives = int(cfg.get("relatives", RELATIVES))
        self.max_candidates = int(cfg.get("max_candidates", MAX_CANDIDATES))
        self.pairs = bool(cfg.get("pairs", True))
        self.relative_selection = cfg.get("relative_selection", "spectral")
        if self.relative_selection not in {"spectral", "mass_feasible", "mass_feasible_if_empty"}:
            raise ValueError(f"unknown class3 relative selection: {self.relative_selection}")
        self.analogue_depth = int(cfg.get("analogue_depth", 100 if self.relative_selection == "spectral" else 1000))
        if self.analogue_depth < 100 or (self.relative_selection == "spectral" and self.analogue_depth != 100):
            raise ValueError("spectral selection uses depth 100; mass_feasible requires depth >= 100")
        self.isdb = bool(cfg.get("isdb", False))  # ISDB relatives (predict/class3/isdb.py)
        self.glacier = bool(cfg.get("glacier", False))  # GLACIER columns (predict/class3/glacier.py)
        if self.relative_selection != "spectral" and self.isdb:
            raise ValueError("mass-feasible selection with ISDB references has not been defined")
        if (self.isdb, self.glacier) != (self.model.isdb, self.model.glacier):
            raise ValueError(f"class3 block isdb={self.isdb}, glacier={self.glacier}, but its model reads isdb={self.model.isdb}, glacier={self.model.glacier}")
        self.generator = Generator(EditTable(combinations=cfg.get("edit_combinations", "standard")))
        self.log = log
        self.timing = {"analogues_s": 0.0, "generate_s": 0.0, "features_s": 0.0, "ranker_s": 0.0, "select_s": 0.0, "molecules": 0, "candidates": 0,
                       "inserted": 0}
        if self.isdb:
            self.timing.update(isdb_s=0.0)
        if self.glacier:
            self.timing.update(glacier_s=0.0, glacier_simulations=0)

    def candidates(self, analogues: dict, smiles_of, mass: float, molecule_id=None, isdb_rels=()) -> list[Candidate]:
        """Steps 1 and 2: one molecule's candidates, at most max_candidates, in SMILES order."""
        cands = None
        if self.relative_selection == "mass_feasible_if_empty":
            shallow = dict(list(analogues.items())[:100])
            rels = all_relatives(shallow, smiles_of, self.relatives)
            cands = self.generator.candidates(mass, rels, self.pairs)
        if self.relative_selection != "spectral" and not cands:
            rels = all_relatives(analogues, smiles_of, len(analogues))
            rels = self.generator.compatible_relatives(mass, rels, self.relatives, self.pairs)
            cands = self.generator.candidates(mass, rels, self.pairs)
        elif self.relative_selection == "spectral":
            rels = all_relatives(analogues, smiles_of, self.relatives, isdb_rels)
            cands = self.generator.candidates(mass, rels, self.pairs)
        trace = getattr(self, "trace", None)
        if trace:
            trace.emit(molecule_id, "generation_search", status="unknown", reason="internal edit-product cap and relative limit; not exhaustive generation")
            trace.emit(molecule_id, "generated_before_limit", [c.smiles for c in cands], boundary="generator return before preorder cap")
        kept = preorder(cands, self.max_candidates)
        if trace:
            trace.emit(molecule_id, "generated_after_limit", [c.smiles for c in kept], limit=self.max_candidates)
        return kept

    def feature_analogues(self, analogues: dict, cands: list[Candidate]) -> dict:
        """Standard 100 relatives plus any deeper provenance used by retained products."""
        if self.relative_selection == "spectral":
            return analogues
        used = {p[1] for c in cands for p in c.provenance}
        return {k: v for i, (k, v) in enumerate(analogues.items()) if i < 100 or k in used}

    def features(self, analogues: dict, smiles_of, query, rows, structures, embedder: StructureEmbedder, n_spectra: int,
                 isdb_rels=()) -> tuple[list[Candidate], np.ndarray, np.ndarray]:
        """Steps 1 to 3 for one molecule: (its candidates, FEATURES, the isdb_only column)."""
        t0 = time.time()
        cands = self.candidates(analogues, smiles_of, query.mass, getattr(query, "molecule_id", None), isdb_rels)
        t1 = time.time()
        X, flag = candidate_features(cands, self.feature_analogues(analogues, cands), structures, rows, n_spectra, isdb_rels)
        t2 = time.time()
        emb, ok = embedder.embed([c.smiles for c in cands]) if cands else (np.zeros((0, 1), np.float32), np.zeros(0, bool))
        X = ranker_columns(X, emb, ok, query)
        self.timing["generate_s"] += t1 - t0
        self.timing["features_s"] += t2 - t1
        self.timing["ranker_s"] += time.time() - t2
        self.timing["candidates"] += len(cands)
        return cands, X, flag

    def scored(self, analogues: dict, smiles_of, query, rows, structures, embedder: StructureEmbedder, n_spectra: int) -> list[tuple[Candidate, float]]:
        """Steps 1 to 4: one molecule's candidates with their P, best first (a model of FEATURES alone)."""
        cands, X, _ = self.features(analogues, smiles_of, query, rows, structures, embedder, n_spectra)
        return ordered(cands, self.model.proba(X, cands))

    def choose(self, scored: dict, pool_path, forbidden=frozenset()) -> dict:
        """Step 5 for every molecule of `scored` ({molecule_id: scored list}): {molecule_id: the chosen candidates}. The
        pool's keys are read once, at the masses of the candidates at or above the threshold."""
        masses = sorted({round(c.mass, 6) for s in scored.values() for c, p in s if p >= self.threshold})
        rows = pool_rows_near(pool_path, masses, log=self.log) if masses and pool_path is not None else {}
        return {m: select(s, self.threshold, len(self.slots), rows, forbidden) for m, s in scored.items()}

    def lists(self, base: dict, side, contexts: dict, hits_of: dict, forbidden, rows_of: dict, ctx, cutoff: float, limit: int, dedup: bool = True) -> dict:
        """{molecule_id: the final list}: `base` maps each molecule to the pool's list (its keys, deduplicated, `limit` +
        len(slots) long when the order allows), `contexts` to its predict.rerank.MoleculeContext, `hits_of` to its library
        hits, `rows_of` to its cleaned spectra; `ctx` is the scorers' Context (the visible library the analogue search
        reads). The chosen candidates' SMILES are registered with the side (MergeRanker.smiles_gen) under KEY_PREFIX +
        their own SMILES."""
        import pandas as pd
        from predict.merge import channel_list
        from predict.scorers import MoleculeInput
        from predict.scorers.analogue import SCORER as ANALOGUE
        t0 = time.time()
        mids = [m for m in base if m in contexts]
        skip = {m for m in mids if self.gate_library and gated(hits_of.get(m), cutoff)}
        todo = [m for m in mids if m not in skip]
        trace = getattr(self, "trace", None)
        if trace:
            for m in skip:
                for stage in ("generated_before_limit", "generated_after_limit", "generation_search"):
                    trace.emit(m, stage, status="not-run", reason="library gate")
        empty = pd.DataFrame()
        if self.relative_selection != "spectral":
            found = ANALOGUE.find([MoleculeInput(m, rows_of.get(m, empty), [], []) for m in todo], ctx, depth=self.analogue_depth) if todo else {}
        else:
            found = {m: ANALOGUE.found[(ctx.key, m)] for m in todo if (ctx.key, m) in ANALOGUE.found}
            missing = [m for m in todo if m not in found]
            if missing:
                found.update(ANALOGUE.find([MoleculeInput(m, rows_of.get(m, empty), [], []) for m in missing], ctx))
        if ANALOGUE.structures is None:
            ANALOGUE.prepare(ctx)
        self.timing["analogues_s"] += time.time() - t0
        embedder = StructureEmbedder(side.scorer.model, getattr(side.scorer, "device", "cpu"))
        rels = {}
        if self.isdb:  # the ISDB search under the run's forbidden keys (nothing on Kaggle and under classes 1 and 2)
            from predict.class3.isdb import SEARCHER
            t = time.time()
            isdb = SEARCHER.lists({m: rows_of.get(m, empty) for m in todo}, frozenset(forbidden or ()), max(1, int(ctx.processes or 1)), log=self.log)
            rels = {m: SEARCHER.relatives(isdb.get(m, {}), found.get(m, {}).keys()) for m in todo}
            self.timing["isdb_s"] += time.time() - t
        made = {m: self.features(found.get(m, {}), side.smiles_of, contexts[m].query, rows_of.get(m, empty), ANALOGUE.structures, embedder,
                                 contexts[m].n_spectra, rels.get(m, ())) for m in todo}
        gl = {}
        if self.glacier:  # every molecule's candidates simulated in one call (the glacier scorer's model, cache and layout)
            from predict.class3 import glacier
            t = time.time()
            sc = glacier.scorer(ctx)
            n0 = sc.timing["simulations"]
            gl = glacier.columns_of({m: ([c.smiles for c in made[m][0]], rows_of.get(m, empty)) for m in todo}, sc, self.log)
            self.timing["glacier_s"] += time.time() - t
            self.timing["glacier_simulations"] += sc.timing["simulations"] - n0
        scored = {m: ordered(c, self.model.proba(model_matrix(self.model.features, X, flag, gl.get(m)), c)) for m, (c, X, flag) in made.items()}
        t1 = time.time()
        chosen = self.choose(scored, side.pool_path, forbidden)
        out = {}
        for m in base:
            keys = []
            for c in chosen.get(m, []):
                k = KEY_PREFIX + c.smiles  # its own SMILES: two molecules choosing tautomers of one metric key keep their own strings
                side.smiles_gen[k] = c.smiles
                keys.append(k)
            if trace:
                trace.keys(m, "selected", keys, side.smiles_of)
            out[m] = channel_list(list(base[m]), keys, self.slots, side.smiles_of, limit, dedup)
            if trace:
                trace.keys(m, "inserted", [k for k in keys if k in out[m]], side.smiles_of)
            self.timing["inserted"] += sum(k in out[m] for k in keys)
        self.timing["select_s"] += time.time() - t1
        self.timing["molecules"] += len(todo)
        self.log(f"class3 channel: {len(mids):,} molecules, {len(skip):,} gated by a library hit, {self.timing['candidates']:,} candidates scored, "
                 f"{self.timing['inserted']:,} inserted so far ({time.time() - t0:.1f} s)")
        return out
