"""Pool evidence and candidate-intrinsic priors for the tree re-ranker (results/rankers/poolprior/README.md): the pool
columns the trees never saw, and what a candidate's structure says about it before any spectrum is read.

Two column groups, in one scorer (`poolprior`) and as two selections (predict/scorers/poolevid.py: the evidence alone;
predict/scorers/poolstruct.py: the structure priors alone), so that the stacked test can read each alone.

1. The pool evidence of the candidate's pool row (EVIDENCE, 30 columns), from the shipped table poolprior_tierA.parquet
   (rankers/poolprior/build_table.py: every tier-A row of build/pool/pool.parquet):
   - the pool's link flags beyond the tier (FLAGS, 13): in_coconut, in_taxonomy, in_pathway, in_pubchemlite, in_chebi,
     in_norman and the seven identifier flags (ChEBI, DrugBank, HMDB, KEGG, LIPID MAPS, MetaboLights, Metabolomics
     Workbench). Never in_library: library membership is the flag every benchmark answer carries and no hidden-test
     class-2 answer can (docs/merges/merge_reranker.md);
   - PubChemLite's eleven annotation categories (LITE: AgroChemInfo, BioPathway, DrugMedicInfo, FoodRelated,
     PharmacoInfo, SafetyInfo, ToxicityInfo, KnownUse, DisorderDisease, Identification, NORMANSLE), the CSV's counts;
   - the taxonomy lineage (TAXA): the distinct organisms linked to the structure (PubChem Target/taxonomy2cid joined to
     taxonomy2info) by kingdom, plants (Viridiplantae), animals (Metazoa), fungi, bacteria (with archaea) and the rest,
     plus the distinct data sources linking it (LOTUS, NPASS, FooDB, HMDB, KNApSAcK, NP Atlas, ...).
   A row the candidate list holds as tier B (MoleculeInput.tier_b, the `tier_b` feature) gets 0 in every evidence
   column, whatever the pool says of its key: a real tier-B row has no flag by the pool's definition, and a regrouped
   table's retiered answer is a tier-B row and must look like one (rankers/README.md, "Regrouped training rows"). A
   tier-A key the table lacks gets NaN. The scorer refuses a MoleculeInput without tiers.
2. The structure priors of the candidate's SMILES (STRUCTURE, 22 columns), computed with RDKit, cached per SMILES:
   np (Ertl's natural-product-likeness, RDKit Contrib NP_Score, the function benchmark/build.py cuts the gnps slice
   with), sa (the synthetic-accessibility score, Contrib SA_Score), heavy atoms, rings, aromatic rings, fsp3, potential
   stereocentres, H-bond donors and acceptors, halogens, fluorine, sulfur and phosphorus presence, nitrogen atoms, the
   glycosidic residues (predict.scorers.frag2's sugars: hexose, deoxyhexose, pentose, uronic acid), the ring-and-double-
   bond equivalent, and the O/C, N/C and H/C ratios; then np's rank (1 = the highest), z and gap to the best other
   candidate within the molecule's list (NaN without a rival). NaN throughout for a SMILES RDKit cannot read.

The selection bias to keep in mind (the README's rule): every benchmark answer is natural-product-like by construction
(tier 2 is COCONUT, the gnps slice was cut at np > 0) while tier-B decoys are mostly synthetic, so the structure priors
are flattered by every benchmark reading, the regrouped ones included.
"""
from __future__ import annotations
from predict.paths import input_path


import atexit
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from predict.scorers import Context, MoleculeInput, Scorer, find_input

ROOT = Path(__file__).resolve().parent.parent.parent
TABLE = "poolprior_tierA.parquet"
LOCAL_TABLE = input_path("build/rankers/poolprior/kaggle_dataset") / TABLE

FLAGS = ("in_coconut", "in_taxonomy", "in_pathway", "in_pubchemlite", "in_chebi", "in_norman", "chebi_id", "drugbank", "hmdb", "kegg",
         "lipidmaps", "metabolights", "metabolomics_workbench")  # the pool's link flags (pool/build.py FLAGS) without in_library
LITE = {"AgroChemInfo": "lite_agrochem", "BioPathway": "lite_biopathway", "DrugMedicInfo": "lite_drugmedic", "FoodRelated": "lite_food",
        "PharmacoInfo": "lite_pharmaco", "SafetyInfo": "lite_safety", "ToxicityInfo": "lite_toxicity", "KnownUse": "lite_knownuse",
        "DisorderDisease": "lite_disorder", "Identification": "lite_identification", "NORMANSLE": "lite_normansle"}
TAXA = ("taxa_plant", "taxa_animal", "taxa_fungi", "taxa_bacteria", "taxa_other", "taxa_src")
EVIDENCE = FLAGS + tuple(LITE.values()) + TAXA
STRUCTURE_ONE = ("np", "sa", "heavy", "rings", "arom_rings", "fsp3", "stereo", "hbd", "hba", "halogen", "has_f", "has_s", "has_p", "n_atoms",
                 "sugar", "rdbe", "o_c", "n_c", "h_c")  # per SMILES
STRUCTURE_LIST = ("np_rank", "np_z", "np_gap")  # within the molecule's list
STRUCTURE = STRUCTURE_ONE + STRUCTURE_LIST
BASE = EVIDENCE + STRUCTURE
CHUNK = 500  # SMILES per worker task
MIN_PARALLEL = 200  # fewer new SMILES than this are computed in the calling process


# ------------------------------------------------------------------------------------------------- the structure priors

_NP_MODEL = None
_SA = None


def _np_model():
    """RDKit Contrib's NP-likeness model (Ertl et al. 2008), read once per process (benchmark/build.py's np_scorer)."""
    global _NP_MODEL
    if _NP_MODEL is None:
        import contextlib
        import io
        import os
        import sys
        from rdkit import RDConfig
        d = os.path.join(RDConfig.RDContribDir, "NP_Score")
        if d not in sys.path:
            sys.path.append(d)
        import npscorer
        with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            _NP_MODEL = npscorer.readNPModel()
        _NP_MODEL = (npscorer, _NP_MODEL)
    return _NP_MODEL


def _sa():
    """RDKit Contrib's synthetic-accessibility scorer (Ertl and Schuffenhauer 2009)."""
    global _SA
    if _SA is None:
        import os
        import sys
        from rdkit import RDConfig
        d = os.path.join(RDConfig.RDContribDir, "SA_Score")
        if d not in sys.path:
            sys.path.append(d)
        import sascorer
        _SA = sascorer
    return _SA


def structure_features(smiles: str) -> np.ndarray:
    """(len(STRUCTURE_ONE),) float64 for one SMILES; NaN throughout when RDKit cannot read it."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors
    from predict.scorers.frag2 import _sugars
    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles else None
    if mol is None or mol.GetNumAtoms() == 0:
        return np.full(len(STRUCTURE_ONE), np.nan)
    n = {"C": 0, "H": 0, "N": 0, "O": 0, "S": 0, "P": 0, "F": 0, "Cl": 0, "Br": 0, "I": 0}
    for a in mol.GetAtoms():
        s = a.GetSymbol()
        if s in n:
            n[s] += 1
        if s != "H":
            n["H"] += a.GetTotalNumHs()
    halogen = n["F"] + n["Cl"] + n["Br"] + n["I"]
    c = n["C"]
    npscorer, model = _np_model()
    try:
        stereo = len(Chem.FindMolChiralCenters(mol, includeUnassigned=True, useLegacyImplementation=False))
    except Exception:
        stereo = np.nan
    try:
        sa = float(_sa().calculateScore(mol))
    except Exception:
        sa = np.nan
    try:
        np_score = float(npscorer.scoreMol(mol, model))
    except Exception:
        np_score = np.nan
    sugar = float(sum(_sugars(mol).values()))
    rdbe = 1.0 + c + (n["N"] + n["P"]) / 2.0 - (n["H"] + halogen) / 2.0
    return np.array([np_score, sa, float(mol.GetNumHeavyAtoms()), float(rdMolDescriptors.CalcNumRings(mol)),
                     float(rdMolDescriptors.CalcNumAromaticRings(mol)), float(rdMolDescriptors.CalcFractionCSP3(mol)), float(stereo),
                     float(rdMolDescriptors.CalcNumHBD(mol)), float(rdMolDescriptors.CalcNumHBA(mol)), float(halogen), float(n["F"] > 0),
                     float(n["S"] > 0), float(n["P"] > 0), float(n["N"]), sugar, rdbe,
                     n["O"] / c if c else np.nan, n["N"] / c if c else np.nan, n["H"] / c if c else np.nan], np.float64)


def _structure_many(smiles_list) -> list:
    return [structure_features(s) for s in smiles_list]


def within_list(v: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(rank, z, gap) of the values `v` within one list: rank 1 is the highest (ties share the better rank), z over the
    valid values (0 when they do not vary), gap = the value minus the best other valid value; NaN where the value is
    NaN, and for rank and gap without another valid value, for z with fewer than two."""
    v = np.asarray(v, np.float64)
    ok = ~np.isnan(v)
    rank, z, gap = np.full(len(v), np.nan), np.full(len(v), np.nan), np.full(len(v), np.nan)
    if ok.sum() == 0:
        return rank, z, gap
    vals = v[ok]
    if ok.sum() >= 2:
        srt = np.sort(vals)  # the mean and sd summed in sorted order, so that the values do not depend on the keys' order
        mean = srt.mean()
        sd = np.sqrt(((srt - mean) ** 2).mean())
        z[ok] = (vals - mean) / sd if sd > 0 else 0.0
        order = srt[::-1]
        rank[ok] = 1 + np.searchsorted(-order, -vals, side="left")  # the count of valid values strictly above
        best, second = order[0], order[1]
        gap[ok] = np.where(vals == best, vals - second, vals - best)  # at a tie for the best, the gap is 0
    return rank, z, gap


# ------------------------------------------------------------------------------------------------------- the evidence

class EvidenceTable:
    """The shipped tier-A table: molecule_key -> its EVIDENCE values (float32), NaN for a key it lacks."""

    def __init__(self, path):
        import pyarrow.parquet as pq
        t = pq.read_table(path)
        missing = [c for c in EVIDENCE if c not in t.column_names]
        if missing:
            raise ValueError(f"{path} lacks the columns {missing}")
        keys = t.column("molecule_key").to_pylist()
        self.index = {k: i for i, k in enumerate(keys)}
        self.values = np.column_stack([t.column(c).to_numpy(zero_copy_only=False).astype(np.float32) for c in EVIDENCE])
        self.n = len(keys)
        self.path = Path(path)

    def rows(self, keys) -> np.ndarray:
        idx = np.fromiter((self.index.get(k, -1) for k in keys), np.int64, len(keys))
        out = np.full((len(keys), len(EVIDENCE)), np.nan)
        ok = idx >= 0
        out[ok] = self.values[idx[ok]]
        return out


# ---------------------------------------------------------------------------------------------------------- the scorer

class PoolPriorScorer(Scorer):
    name = "poolprior"
    version = "1"
    evidence = True
    structure = True
    columns = tuple(f"poolprior_{c}" for c in BASE)

    def __init__(self):
        self.table: EvidenceTable | None = None
        self.cache: dict[str, np.ndarray] = {}
        self._pool = None
        self._pool_size = 0
        self.timing = {"structures": 0, "evidence_missing_keys": 0}
        self._models_logged = False  # the Contrib models' paths, logged once (the kernel's log must show them)

    def prepare(self, ctx: Context) -> None:
        if self.structure and not self._models_logged:  # load the two RDKit Contrib models here once and say where from
            import os
            npm, _ = _np_model()
            sa = _sa()
            ctx.log(f"{self.name}: NP-likeness model {os.path.join(os.path.dirname(npm.__file__), 'publicnp.model.gz')} "
                    f"(npscorer {npm.__file__}); SA scorer {sa.__file__}")
            self._models_logged = True
        if self.evidence and self.table is None:
            path = find_input(TABLE, LOCAL_TABLE)
            if path is None:
                raise FileNotFoundError(f"{TABLE} not found: rankers/poolprior/build_table.py writes {LOCAL_TABLE}; on Kaggle attach the dataset")
            self.table = EvidenceTable(path)
            ctx.log(f"{self.name}: {self.table.n:,} tier-A rows from {path}")

    def _get_pool(self, processes: int):
        if self._pool is None or self._pool_size != processes:
            self.close()
            self._pool = get_context("spawn").Pool(processes)
            self._pool_size = processes
            atexit.register(self.close)
        return self._pool

    def close(self) -> None:
        if self._pool is not None:
            self._pool.terminate()
            self._pool = None
            self._pool_size = 0

    def structures(self, smiles_list, processes: int = 1) -> None:
        """The structure priors of every SMILES of `smiles_list` into the cache."""
        todo = [s for s in dict.fromkeys(smiles_list) if s not in self.cache]
        if not todo:
            return
        self.timing["structures"] += len(todo)
        if processes > 1 and len(todo) >= MIN_PARALLEL:
            chunks = [todo[i:i + CHUNK] for i in range(0, len(todo), CHUNK)]
            for part, res in zip(chunks, self._get_pool(processes).map(_structure_many, chunks)):
                self.cache.update(zip(part, res))
        else:
            for s in todo:
                self.cache[s] = structure_features(s)

    def evidence_rows(self, m: MoleculeInput) -> np.ndarray:
        if m.tier_b is None:
            raise ValueError(f"{self.name} needs MoleculeInput.tier_b (each candidate's tier as the list holds it) for molecule {m.molecule_id}")
        tb = np.asarray(m.tier_b, np.float64)
        if tb.shape != (len(m.keys),):
            raise ValueError(f"{self.name}: tier_b has shape {tb.shape} for {len(m.keys)} keys (molecule {m.molecule_id})")
        E = self.table.rows(m.keys)
        self.timing["evidence_missing_keys"] += int((np.isnan(E[:, 0]) & (tb == 0)).sum())
        E[tb > 0] = 0.0  # a row the list holds as tier B carries no flag, category or lineage (a retiered answer included)
        E[np.isnan(tb)] = np.nan
        return E

    def structure_rows(self, m: MoleculeInput) -> np.ndarray:
        n = len(m.keys)
        if n == 0:
            return np.zeros((0, len(STRUCTURE)))
        S = np.vstack([self.cache[s] for s in m.smiles])
        rank, z, gap = within_list(S[:, STRUCTURE_ONE.index("np")])
        return np.column_stack([S, rank, z, gap])

    def score(self, molecules: list[MoleculeInput], ctx: Context) -> dict[str, np.ndarray]:
        if self.structure:
            self.structures([s for m in molecules for s in m.smiles], ctx.processes)
        out = {}
        for m in molecules:
            parts = []
            if self.evidence:
                parts.append(self.evidence_rows(m))
            if self.structure:
                parts.append(self.structure_rows(m))
            out[m.molecule_id] = np.hstack(parts) if len(m.keys) else np.zeros((0, len(self.columns)))
        return out


SCORER = PoolPriorScorer()
