"""adductfit: can the candidate form the ions observed for its molecule? (results/rankers/adductfit/README.md; the rules
were pre-registered in results/rankers/adductfit/PREREGISTRATION.md before any reading.)

Each query spectrum names its adduct, and a molecule has 1 to 16 spectra, often under several of the ten test adducts.
Whether a structure forms [M+H]+, [M+NH4]+, [M+Na]+, [M-H]- or [M+Cl]- depends on its ionisation energetics: a basic
site to protonate, an acidic site to deprotonate, oxygens to hold a metal or ammonium ion, a hydroxyl to leave as water.
Same-formula isomers can differ in exactly these groups (an acid against an ester, an amine against an amide, an
alcohol against an ether). The scorer reads the candidate's SMILES (RDKit SMARTS and the topological distance matrix)
and the molecule's adduct labels; nothing else.

Per candidate structure (`structure`):
  charged      the net formal charge is not 0 (a permanent ion: quaternary N, a cationic dye, an anion); every
               capability is then 0 (the labelled singly charged adduct of the drawn ion is implausible)
  pa_class     the highest proton-affinity class of its sites (gas-phase proton affinity, kJ/mol; NH3 is 854):
               3  >= ~900: aliphatic amine, amidine or guanidine, pyridine-like aromatic N, a protonated N or an
                  anionic atom of a zwitterion
               2  ~850-900: amide-type N (N bonded to C=O or C=S, lactams, ureas, carbamates, pyridones), aniline N,
                  imine or oxime C=N, N-oxide, sulfoxide, phosphoryl P=O
               1  any other O, N or S atom (carbonyl, ether, alcohol, ester, thioether, nitro, nitrile)
               0  none
  acid_class   3 a strong acid (pKa <~ 5: carboxylic acid or carboxylate, sulfonic acid or sulfate, phosphate or
                 phosphonate OH, acyl sulfonamide, tetrazole NH)
               2 a weak acid (pKa ~ 6-11: phenol, enol, imide NH, sulfonamide NH, hydroxamic acid, 1,3-dicarbonyl CH,
                 thiol)
               1 any other O-H, N-H or S-H (alcohol, amide NH, amine NH, azole NH)
               0 no acidic hydrogen
  n_leave      hydroxyls that can leave as water: OH on an sp3 carbon plus the OH of a neutral carboxylic acid
  n_act        activated hydroxyls among them (tertiary, allylic or benzylic carbinol: a stabilised cation)
  n_o          oxygen atoms
  o_pairs      pairs of oxygen atoms 3 or 4 bonds apart (a 5- or 6-membered chelate ring with a metal ion: diols,
               glycosides, 1,2- and 1,3-dioxygen and dicarbonyl arrangements)
  donors       neutral hydrogen-bond donors: O, N or S atoms carrying H, less the acidic atoms of the strong acids
  strong       a strong acid is present (acid_class 3)

Capability per test adduct (levels 0, 1/3, 2/3, 1; 0 for every adduct of a charged structure):
  [M+H]+          pa_class / 3
  [M+NH4]+        0 without O or with pa_class 3 (a site above NH3's proton affinity takes the proton: [M+H]+);
                  1/3 with pa_class 2; else 1 with >= 2 O, 2/3 with 1 O
  [M+Na]+, [M+K]+ 0 without O; 1/3 with O but no chelating pair; 2/3 with 1-2 pairs; 1 with >= 3 pairs; then 1/3
                  less (floor 0) with pa_class 3 (a strong base forms [M+H]+ instead)
  [M-H2O+H]+      water(1); [M-2H2O+H]+ water(2), with water(k) = 1 when n_leave >= k and n_act >= 1, 2/3 when
                  n_leave >= k, 1/3 when n_leave >= k - 1 and n_o >= k (water from another oxygen), else 0
  [M-H]-          acid_class / 3
  [M-H2O-H]-      min([M-H]-, water(1))
  [M+CH2O2-H]-, [M+Cl]-   anion attachment to a neutral molecule's donors: without a strong acid 1 with >= 2 donors,
                  2/3 with 1, 1/3 with none; with a strong acid (it deprotonates instead) 1/3 with >= 1 donor, else 0

Columns (per candidate, over the molecule's observed test adducts A, the distinct adduct labels of its spectra):
  cap_min      the least plausible ion this candidate has to form: min over A of the capability (the primary)
  cap_mean     the mean over A
  cap_<a>      the capability for adduct a when a is in A, else NaN (ten columns: h, nh4, h2o_h, 2h2o_h, na, k, mh,
               h2o_mh, fa, cl)
  llr          the likelihood version: sum over a in A and over the binary FLAGS f of the log-likelihood ratio of the
               candidate's f, answer against same-formula rival, among tier-2 molecules observed under a (a naive-Bayes
               score as frag2's loss_nb; the table predict/scorers/adductfit_params.json is fitted by
               rankers/adductfit/likelihood.py; NaN without a table)
  llr_spec     llr less |A| times the same sum under the pooled table (every molecule once, whatever its adducts): the
               adduct-specific part of llr, without the general answer-against-rival prior of the groups
  <c>_rank, <c>_z, <c>_gap  for c in cap_min, cap_mean, llr, within the candidate's same-formula group (the candidates of
               its heavy-atom composition among the molecule's keys): rank 1 + the members strictly above (lower is
               better), z (value - group mean) / group sd (0 when the sd is 0), gap the value less the best other member
               (NaN for a singleton group or a NaN value)
NaN where a value does not exist (an unparsable SMILES, no test adduct among the molecule's spectra). Values depend on
the candidate set (the groups), never on the order of the keys.
"""
from __future__ import annotations

import json
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from clean.adducts import TEST_ADDUCTS
from predict.scorers import Context, MoleculeInput, Scorer

PARAMS = Path(__file__).with_name("adductfit_params.json")

SHORT = {"[M+H]+": "h", "[M+NH4]+": "nh4", "[M-H2O+H]+": "h2o_h", "[M-2H2O+H]+": "2h2o_h", "[M+Na]+": "na", "[M+K]+": "k",
         "[M-H]-": "mh", "[M-H2O-H]-": "h2o_mh", "[M+CH2O2-H]-": "fa", "[M+Cl]-": "cl"}
ADDUCTS = tuple(TEST_ADDUCTS)
assert set(SHORT) == set(ADDUCTS)

SMARTS = {
    # strong acids (pKa <~ 5)
    "carboxylic": "[CX3](=O)[OX2H1,OX1-]",
    "sulfo": "[SX4](=O)(=O)[OX2H1,OX1-]",
    "phospho": "[PX4](=O)[OX2H1,OX1-]",
    "acylsulfonamide": "[CX3](=O)[NX3H1][SX4](=O)=O",
    "tetrazole": "[$([nH]1nnnc1),$([nH]1nncn1)]",
    # weak acids (pKa ~ 6-11)
    "phenol": "[OX2H1]c",
    "enol": "[OX2H1][CX3]=[CX3]",
    "imide": "[#6](=[OX1])[#7X3H1][#6](=[OX1])",
    "sulfonamide_nh": "[SX4](=O)(=O)[NX3;H1,H2]",
    "hydroxamic": "[CX3](=O)[NX3][OX2H1]",
    "dicarbonyl_ch": "[#6X3](=O)[CX4;H1,H2][#6X3](=O)",
    "thiol": "[SX2H1]",
    # proton-affinity class 3 sites (>= ~900 kJ/mol)
    "amine": "[NX3;+0;!$(N-[!#6;!#1]);!$(N-[#6;!X4])]",
    "amidine": "[NX3;+0;!$(N-[#6,#16]=[#8,#16])][CX3]=[NX2;+0;!$(N-[#7,#8]);!$(N-[#6,#16]=[#8,#16])]",
    "aromatic_n": "[nX2;+0]",
    "protonated_n": "[#7+;!H0]",
    "anion": "[#8-,#7-,#16-;!$(*-[#7+,#15+,#16+])]",  # a zwitterion's anionic site, not a charge-separated group (nitro, N-oxide)
    # proton-affinity class 2 sites (~850-900 kJ/mol)
    "amide_n": "[#7;+0;$([#7]-,:[#6]=[#8,#16])]",
    "aniline": "[NX3;+0;$(N-a);!$(N-[#6,#16,#15]=[#7,#8,#16]);!$(N-[#7,#8,#16])]",
    "imine": "[CX3]=[NX2;+0]",
    "n_oxide": "[#7+;!$([#7+]=O);$([#7+]-[OX1-])]",
    "sulfoxide": "[SX3]=[OX1]",
    "phosphoryl": "[PX4]=[OX1]",
    # water loss and donors
    "oh_sp3": "[OX2H1][CX4]",
    "cooh_oh": "[OX2H1][CX3]=O",
    "oh_activated": "[OX2H1][CX4;$([CX4](-[#6])(-[#6])-[#6]),$([CX4]-[#6X3]=[#6X3]),$([CX4]-a)]",
    "donor": "[#7,#8,#16;!H0]",
}
STRONG = ("carboxylic", "sulfo", "phospho", "acylsulfonamide", "tetrazole")
WEAK = ("phenol", "enol", "imide", "sulfonamide_nh", "hydroxamic", "dicarbonyl_ch", "thiol")
PA3 = ("amine", "amidine", "aromatic_n", "protonated_n", "anion")
PA2 = ("amide_n", "aniline", "imine", "n_oxide", "sulfoxide", "phosphoryl")
# the atoms whose H a strong acid gives up (the first atom of a match unless noted): excluded from the neutral donors
STRONG_H = {"carboxylic": 2, "sulfo": 3, "phospho": 2, "acylsulfonamide": 2, "tetrazole": 0}

FIELDS = ("charged", "pa_class", "acid_class", "n_leave", "n_act", "n_o", "o_pairs", "donors", "strong", "hetero")
FLAGS = ("acid_strong", "acid_weak", "xh", "base_strong", "base_mid", "leave1", "leave2", "activated", "chelate1",
         "chelate3", "donors2", "charged")
BASE = ("cap_min", "cap_mean") + tuple(f"cap_{SHORT[a]}" for a in ADDUCTS) + ("llr", "llr_spec")
RELATIVE = ("cap_min", "cap_mean", "llr")
COLUMNS = tuple(f"adductfit_{b}" for b in BASE) + tuple(f"adductfit_{c}_{r}" for c in RELATIVE for r in ("rank", "z", "gap"))

_PATTERNS = None


def _patterns():
    global _PATTERNS
    if _PATTERNS is None:
        from rdkit import Chem
        _PATTERNS = {k: Chem.MolFromSmarts(v) for k, v in SMARTS.items()}
        bad = [k for k, v in _PATTERNS.items() if v is None]
        if bad:
            raise ValueError(f"adductfit: SMARTS that RDKit cannot parse: {bad}")
    return _PATTERNS


class Structure:
    """One candidate's heavy-atom composition, its SMARTS counts (aligned with SMARTS) and FIELDS."""
    __slots__ = ("composition", "counts", "fields")

    def __init__(self, composition: str, counts: np.ndarray, fields: np.ndarray):
        self.composition, self.counts, self.fields = composition, counts, fields

    def field(self, name: str) -> float:
        return float(self.fields[FIELDS.index(name)])


def structure(smiles: str) -> Structure | None:
    """The Structure of one SMILES; None when RDKit cannot parse it."""
    from collections import Counter
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles else None
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    atoms = list(mol.GetAtoms())
    c = Counter(a.GetSymbol() for a in atoms if a.GetAtomicNum() > 1)
    composition = "".join(f"{el}{c[el]}" for el in sorted(c))
    pats = _patterns()
    matches = {k: mol.GetSubstructMatches(p) for k, p in pats.items()}
    counts = np.array([len(matches[k]) for k in SMARTS], np.float64)
    n = {k: len(v) for k, v in matches.items()}
    charged = float(sum(a.GetFormalCharge() for a in atoms) != 0)
    hetero = sum(1 for a in atoms if a.GetAtomicNum() in (7, 8, 16))
    if any(n[k] for k in PA3):
        pa = 3
    elif any(n[k] for k in PA2):
        pa = 2
    else:
        pa = 1 if hetero else 0
    strong = any(n[k] for k in STRONG)
    donor_atoms = {m[0] for m in matches["donor"]}
    if strong:
        acid = 3
    elif any(n[k] for k in WEAK):
        acid = 2
    else:
        acid = 1 if donor_atoms else 0
    strong_atoms = {m[STRONG_H[k]] for k in STRONG for m in matches[k]}
    donors = len(donor_atoms - strong_atoms)
    leave = {m[0] for m in matches["oh_sp3"]} | {m[0] for m in matches["cooh_oh"]}
    act = {m[0] for m in matches["oh_activated"]}
    oxy = [a.GetIdx() for a in atoms if a.GetAtomicNum() == 8]
    pairs = 0
    if len(oxy) > 1:
        d = Chem.GetDistanceMatrix(mol)[np.ix_(oxy, oxy)]
        iu = np.triu_indices(len(oxy), 1)
        pairs = int(np.isin(d[iu], (3, 4)).sum())
    fields = np.array([charged, pa, acid, len(leave), len(act), len(oxy), pairs, donors, float(strong), hetero], np.float64)
    return Structure(composition, counts, fields)


def _water(f: dict, k: int) -> float:
    if f["n_leave"] >= k and f["n_act"] >= 1:
        return 1.0
    if f["n_leave"] >= k:
        return 2 / 3
    if f["n_leave"] >= k - 1 and f["n_o"] >= k:
        return 1 / 3
    return 0.0


def capability(s: Structure | None) -> np.ndarray:
    """The capability of each test adduct (aligned with ADDUCTS; levels 0, 1/3, 2/3, 1); NaN for None."""
    if s is None:
        return np.full(len(ADDUCTS), np.nan)
    f = dict(zip(FIELDS, s.fields))
    if f["charged"]:
        return np.zeros(len(ADDUCTS))
    pa, o = f["pa_class"], f["n_o"]
    if o == 0 or pa == 3:
        nh4 = 0.0
    elif pa == 2:
        nh4 = 1 / 3
    else:
        nh4 = 1.0 if o >= 2 else 2 / 3
    if o == 0:
        metal = 0.0
    else:
        metal = 1 / 3 if f["o_pairs"] == 0 else (2 / 3 if f["o_pairs"] <= 2 else 1.0)
        if pa == 3:
            metal = max(0.0, metal - 1 / 3)
    mh = f["acid_class"] / 3
    if not f["strong"]:
        anion = 1.0 if f["donors"] >= 2 else (2 / 3 if f["donors"] == 1 else 1 / 3)
    else:
        anion = 1 / 3 if f["donors"] >= 1 else 0.0
    w1, w2 = _water(f, 1), _water(f, 2)
    cap = {"[M+H]+": pa / 3, "[M+NH4]+": nh4, "[M-H2O+H]+": w1, "[M-2H2O+H]+": w2, "[M+Na]+": metal, "[M+K]+": metal,
           "[M-H]-": mh, "[M-H2O-H]-": min(mh, w1), "[M+CH2O2-H]-": anion, "[M+Cl]-": anion}
    return np.array([cap[a] for a in ADDUCTS], np.float64)


def flags(s: Structure | None) -> np.ndarray:
    """The binary groups of the likelihood version (aligned with FLAGS); NaN for None."""
    if s is None:
        return np.full(len(FLAGS), np.nan)
    f = dict(zip(FIELDS, s.fields))
    return np.array([f["acid_class"] == 3, f["acid_class"] >= 2, f["acid_class"] >= 1, f["pa_class"] == 3, f["pa_class"] >= 2,
                     f["n_leave"] >= 1, f["n_leave"] >= 2, f["n_act"] >= 1, f["o_pairs"] >= 1, f["o_pairs"] >= 3,
                     f["donors"] >= 2, f["charged"] == 1], np.float64)


def observed_adducts(rows) -> list[str]:
    """The distinct test adducts of a molecule's spectra (rows in test.parquet's schema, already cleaned), in ADDUCTS'
    order."""
    if rows is None or len(rows) == 0 or "adduct" not in getattr(rows, "columns", ()):
        return []
    seen = set(rows["adduct"].dropna().astype(str))
    return [a for a in ADDUCTS if a in seen]


def llr_terms(table: dict | None, F: np.ndarray, adducts: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """(llr, llr_spec) of candidates with flags F (n, len(FLAGS)) under the molecule's adducts; NaN without a table,
    without adducts or for a candidate whose flags are NaN."""
    n = len(F)
    if table is None or not adducts:
        return np.full(n, np.nan), np.full(n, np.nan)
    if tuple(table["flags"]) != FLAGS:
        raise ValueError("adductfit: the likelihood table's flags differ from FLAGS")
    G = np.nan_to_num(F)

    def term(t):
        p, q = np.asarray(t["present"], np.float64), np.asarray(t["absent"], np.float64)
        return G @ p + (1 - G) @ q

    llr = sum(term(table["adducts"][a]) for a in adducts)
    spec = llr - len(adducts) * term(table["pooled"])
    bad = np.isnan(F).any(axis=1)
    llr[bad], spec[bad] = np.nan, np.nan
    return llr, spec


def group_relative(v: np.ndarray, comp: np.ndarray) -> np.ndarray:
    """(n, 3): rank, z and gap of `v` within the groups of equal `comp` (the module docstring); NaN for a NaN value."""
    out = np.full((len(v), 3), np.nan)
    for c in np.unique(comp):
        idx = np.flatnonzero(comp == c)
        x = v[idx]
        ok = ~np.isnan(x)
        if not ok.any():
            continue
        xs = np.sort(x[ok])
        i, xo = idx[ok], x[ok]
        out[i, 0] = 1 + len(xs) - np.searchsorted(xs, xo, side="right")
        if len(xs) >= 2:
            sd = xs.std()
            out[i, 1] = 0.0 if sd == 0 else (xo - xs.mean()) / sd
            top, n_top = xs[-1], int(np.sum(xs == xs[-1]))
            below = xs[xs < top]
            second = below[-1] if len(below) else np.nan
            best_other = np.where((xo == top) & (n_top == 1), second, top)  # the best member other than itself
            out[i, 2] = xo - best_other
    return out


def molecule_features(structs: list, adducts: list[str], table: dict | None) -> np.ndarray:
    """The (len(structs), len(COLUMNS)) matrix of one molecule's candidates (structs aligned with its keys)."""
    n = len(structs)
    X = np.full((n, len(COLUMNS)), np.nan)
    if n == 0:
        return X
    C = np.array([capability(s) for s in structs]).reshape(n, len(ADDUCTS))
    F = np.array([flags(s) for s in structs]).reshape(n, len(FLAGS))
    col = {c: i for i, c in enumerate(COLUMNS)}
    if adducts:
        ai = [ADDUCTS.index(a) for a in adducts]
        X[:, col["adductfit_cap_min"]] = C[:, ai].min(axis=1)
        X[:, col["adductfit_cap_mean"]] = C[:, ai].mean(axis=1)
        for a in adducts:
            X[:, col[f"adductfit_cap_{SHORT[a]}"]] = C[:, ADDUCTS.index(a)]
    llr, spec = llr_terms(table, F, adducts)
    X[:, col["adductfit_llr"]], X[:, col["adductfit_llr_spec"]] = llr, spec
    comp = np.array([s.composition if s is not None else f"?{i}" for i, s in enumerate(structs)], dtype=object)
    for b in RELATIVE:
        R = group_relative(X[:, col[f"adductfit_{b}"]], comp)
        for k, r in enumerate(("rank", "z", "gap")):
            X[:, col[f"adductfit_{b}_{r}"]] = R[:, k]
    return X


def structures(smiles_list, processes: int = 1, chunksize: int = 256) -> list:
    smiles_list = list(smiles_list)
    if processes <= 1 or len(smiles_list) < 200:
        return [structure(s) for s in smiles_list]
    with get_context("spawn").Pool(processes) as pool:
        return pool.map(structure, smiles_list, chunksize=chunksize)


def load_table(path: Path | str | None = PARAMS) -> dict | None:
    if path is None or not Path(path).exists():
        return None
    return json.loads(Path(path).read_text())


class AdductfitScorer(Scorer):
    name = "adductfit"
    columns = COLUMNS
    uses_library = False
    version = "1"

    def __init__(self, table: dict | None = None, table_path: Path | str | None = PARAMS):
        self.structs: dict = {}
        self._table = table
        self._table_path = table_path

    @property
    def table(self) -> dict | None:
        if self._table is None:
            self._table = load_table(self._table_path)
        return self._table

    def ensure(self, smiles, processes: int = 1, log=print) -> None:
        todo = sorted({s for s in smiles if s not in self.structs})
        if not todo:
            return
        t = time.time()
        for s, st in zip(todo, structures(todo, processes)):
            self.structs[s] = st
        log(f"adductfit: {len(todo)} structures in {time.time() - t:.1f} s")

    def score(self, molecules: list[MoleculeInput], ctx: Context) -> dict[str, np.ndarray]:
        self.ensure([s for m in molecules for s in m.smiles], ctx.processes, ctx.log)
        out = {}
        table = self.table
        for m in molecules:
            out[m.molecule_id] = molecule_features([self.structs[s] for s in m.smiles], observed_adducts(m.rows), table)
        return out


SCORER = AdductfitScorer()
