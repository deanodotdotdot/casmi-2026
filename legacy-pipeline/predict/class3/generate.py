"""The class-3 generator (results/rankers/class3/README.md, "The generator").

For a molecule of neutral mass M and its library relatives r (the analogue search's best molecules, best first), with
Delta = M - mass(r) (the relative's exact mass from its structure, so that only the query's measurement error enters):

  1. the edits         every edit e of the table (edits.json) with |Delta - mass(e)| <= TOL_PPM * M, and every pair of
                       edits of the pair families (never an edit with its own reverse) with |Delta - mass(e1) - mass(e2)|
                       within the same tolerance. The product's composition is then the relative's plus the edits', so
                       its exact mass is within TOL_PPM of M: the heavy-atom composition the precursor allows.
  2. the products      each edit applied at every match of every site (RDKit RunReactants on the relative with its
                       stereochemistry removed); each product sanitised, its exact mass checked against the relative's
                       plus the edit's (1e-4 Da) and its net charge against the relative's, written as RDKit's canonical
                       SMILES; a pair applies its second edit to every product of the first (at most MAX_INTERMEDIATE of
                       them, in canonical-SMILES order). At most MAX_PRODUCTS products per relative and edit (or pair).
  3. the candidates    deduplicated by canonical SMILES, each with its provenance: the relatives and edits that made it and
                       how many products each of those made (the sites); then by the scorer's metric key
                       (predict.merge.metric_key: stereochemistry removed, RDKit's canonical tautomer, the InChIKey's first
                       block), keeping the first in canonical-SMILES order and merging the provenance; a candidate without
                       a metric key is dropped (it could never match).
  4. pool rows dropped by drop_pool_rows: a candidate whose metric key or own InChIKey first block is a key of a pool row
                       the run may propose (forbidden keys excluded) is the pool's to propose.

Deterministic: the same relatives and mass give the same candidates in the same order, whatever the call order (the
caches hold pure functions of their keys).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

EDITS = Path(__file__).resolve().parent / "edits.json"
TOL_PPM = 5.0  # the composition check: the product's exact mass within this of the molecule's neutral mass
MASS_CHECK_DA = 1e-4  # a product's exact mass must equal the relative's plus the edits' within this
MAX_INTERMEDIATE = 60  # a pair's first-edit products carried into its second edit
MAX_PRODUCTS = 400  # products kept per relative and edit (or pair), in canonical-SMILES order
MIN_DELTA_DA = 0.5  # a relative at the query's own mass (an isomer, or the molecule itself) gets no edit


@dataclass(frozen=True)
class Edit:
    name: str
    family: str
    direction: str
    formula: str
    mass: float
    sites: tuple  # ((site name, reaction SMARTS), ...)


@lru_cache(maxsize=None)
def _reaction(smarts: str):
    from rdkit.Chem import AllChem
    rxn = AllChem.ReactionFromSmarts(smarts)
    rxn.Initialize()
    return rxn


class EditTable:
    """The edits of edits.json, the pairs of the pair families, and the mass lookups."""

    def __init__(self, path=EDITS, *, combinations: str = "standard"):
        doc = json.loads(Path(path).read_text())
        self.path = Path(path)
        self.edits = [Edit(e["name"], e["family"], e["direction"], e["formula"], float(e["mass"]), tuple((s["site"], s["smarts"]) for s in e["sites"]))
                      for e in doc["edits"]]
        self.index = {e.name: i for i, e in enumerate(self.edits)}
        fams = set(doc["pair_families"])
        core = [i for i, e in enumerate(self.edits) if e.family in fams]
        self.pairs = [(i, j) for a, i in enumerate(core) for j in core[a:]
                      if not (self.edits[i].family == self.edits[j].family and self.edits[i].direction != self.edits[j].direction)]
        if combinations == "conjugate_exchange":
            other = [i for i, e in enumerate(self.edits) if e.family not in fams]
            self.pairs += [(i, j) for i in other for j in other
                           if self.edits[i].direction == "remove" and self.edits[j].direction == "add"
                           and self.edits[i].family != self.edits[j].family]
        elif combinations != "standard":
            raise ValueError(f"unknown class3 edit combinations: {combinations}")
        combos = [(i,) for i in range(len(self.edits))] + list(self.pairs)
        mass = np.array([sum(self.edits[k].mass for k in c) for c in combos])
        keep = np.abs(mass) >= MIN_DELTA_DA
        o = np.argsort(mass[keep], kind="stable")
        self.combos = [c for c, k in zip(combos, keep) if k]
        self.combos = [self.combos[i] for i in o]
        self.combo_mass = mass[keep][o]

    def match(self, delta: float, tol: float) -> list[tuple]:
        """The edit combinations (one edit or a pair, as index tuples) whose mass is within `tol` of `delta`, in the
        table's order (by mass, then single edits before pairs)."""
        lo, hi = np.searchsorted(self.combo_mass, [delta - tol, delta + tol + 1e-12])
        return sorted(self.combos[lo:hi], key=lambda c: (len(c), c))

    def label(self, combo: tuple) -> str:
        return " + ".join(self.edits[i].name for i in combo)


@dataclass
class Relative:
    """One library relative of the molecule: its key, SMILES, rank among the analogues (1 = best) and similarities."""
    key: str
    smiles: str
    rank: int
    sim: float = float("nan")
    cos: float = float("nan")


@dataclass
class Candidate:
    """One generated structure: canonical SMILES (no stereochemistry), metric key, exact mass, provenance (tuples of
    (relative rank, relative key, edit combination as names, products of that relative and combination))."""
    smiles: str
    mass: float
    key: str | None = None
    inchikey14: str | None = None
    provenance: list = field(default_factory=list)


class Generator:
    """The generator with its caches (parsed relatives, products per relative and edit)."""

    def __init__(self, table: EditTable | None = None, tol_ppm: float = TOL_PPM, max_products: int = MAX_PRODUCTS,
                 max_intermediate: int = MAX_INTERMEDIATE):
        self.table = table or EditTable()
        self.tol_ppm, self.max_products, self.max_intermediate = float(tol_ppm), int(max_products), int(max_intermediate)
        self._parsed: dict = {}
        self._products: dict = {}
        self.timing = {"apply_s": 0.0, "keys_s": 0.0, "applications": 0}

    # ------------------------------------------------------------------------------------------------- one structure

    def parsed(self, smiles: str):
        """(mol without stereochemistry, exact mass, net charge) of a SMILES, or None (unparsable, several components)."""
        if smiles in self._parsed:
            return self._parsed[smiles]
        from rdkit import Chem, RDLogger
        from rdkit.Chem import Descriptors
        RDLogger.DisableLog("rdApp.*")
        out = None
        mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles and "." not in smiles else None
        if mol is not None:
            Chem.RemoveStereochemistry(mol)
            out = (mol, float(Descriptors.ExactMolWt(mol)), Chem.GetFormalCharge(mol))
        self._parsed[smiles] = out
        return out

    def apply(self, smiles: str, edit: int) -> tuple:
        """The canonical SMILES of the products of one edit at every site of a structure (sorted, at most max_products)."""
        ck = (smiles, edit)
        if ck in self._products:
            return self._products[ck]
        import time
        from rdkit import Chem
        from rdkit.Chem import Descriptors
        t0 = time.time()
        p = self.parsed(smiles)
        out: set = set()
        if p is not None:
            mol, mass, charge = p
            e = self.table.edits[edit]
            target = mass + e.mass
            for _, smarts in e.sites:
                for prods in _reaction(smarts).RunReactants((mol,), 5000):
                    q = prods[0]
                    try:
                        Chem.SanitizeMol(q)
                    except Exception:  # noqa: BLE001  (an impossible valence at a site: not a structure)
                        continue
                    if abs(Descriptors.ExactMolWt(q) - target) > MASS_CHECK_DA or Chem.GetFormalCharge(q) != charge:
                        continue
                    Chem.RemoveStereochemistry(q)
                    s = Chem.MolToSmiles(q)
                    if s and "." not in s:
                        out.add(s)
        res = tuple(sorted(out)[: self.max_products])
        self._products[ck] = res
        self.timing["apply_s"] += time.time() - t0
        self.timing["applications"] += 1
        return res

    def apply_combo(self, smiles: str, combo: tuple) -> tuple:
        """Products of one edit, or of a pair applied in order (the second edit on each of at most max_intermediate
        products of the first)."""
        first = self.apply(smiles, combo[0])
        if len(combo) == 1:
            return first
        out: set = set()
        for s in first[: self.max_intermediate]:
            out.update(self.apply(s, combo[1]))
        if combo[0] != combo[1]:  # the other order reaches sites the first edit creates or removes
            for s in self.apply(smiles, combo[1])[: self.max_intermediate]:
                out.update(self.apply(s, combo[0]))
        return tuple(sorted(out)[: self.max_products])

    # ------------------------------------------------------------------------------------------------- one molecule

    def compatible_relatives(self, mass: float, relatives: list[Relative], limit: int = 20,
                             pairs: bool = True) -> list[Relative]:
        """First `limit` spectral relatives with an allowed edit matching the precursor.

        Keep their original ranks; this filter consumes no query structure or pool
        answer. Parsed structures and the edit-mass index are the generator's own.
        """
        if limit < 1:
            raise ValueError("relative limit must be positive")
        out = []
        for r in relatives:
            parsed = self.parsed(r.smiles)
            if parsed is None or abs(mass - parsed[1]) < MIN_DELTA_DA:
                continue
            combos = self.table.match(mass - parsed[1], self.tol_ppm * 1e-6 * mass)
            if any(pairs or len(c) == 1 for c in combos):
                out.append(r)
                if len(out) == limit:
                    break
        return out

    def candidates(self, mass: float, relatives: list[Relative], pairs: bool = True) -> list[Candidate]:
        """The candidates of a molecule of neutral mass `mass` from its relatives (steps 1 and 2 of the module's doc), one
        per canonical SMILES, in SMILES order, without their metric keys."""
        tol = self.tol_ppm * 1e-6 * mass
        by_smiles: dict[str, Candidate] = {}
        for r in relatives:
            p = self.parsed(r.smiles)
            if p is None:
                continue
            delta = mass - p[1]
            if abs(delta) < MIN_DELTA_DA:
                continue
            for combo in self.table.match(delta, tol):
                if len(combo) > 1 and not pairs:
                    continue
                prods = self.apply_combo(r.smiles, combo)
                names = tuple(self.table.edits[i].name for i in combo)
                for s in prods:
                    c = by_smiles.get(s)
                    if c is None:
                        c = by_smiles[s] = Candidate(s, p[1] + sum(self.table.edits[i].mass for i in combo))
                    c.provenance.append((r.rank, r.key, names, len(prods)))
        return [by_smiles[s] for s in sorted(by_smiles)]

    def generate(self, mass: float, relatives: list[Relative], pairs: bool = True) -> list[Candidate]:
        """candidates() deduplicated by metric key (step 3 of the module's doc)."""
        return self.keyed(self.candidates(mass, relatives, pairs))

    def keyed(self, cands: list[Candidate]) -> list[Candidate]:
        """The candidates with their metric keys and InChIKey first blocks, one per metric key (the first in the given
        order keeps its SMILES, the provenances merged), those without a key dropped."""
        import time
        from predict.merge import metric_key
        t0 = time.time()
        out: dict[str, Candidate] = {}
        for c in cands:
            k = metric_key(c.smiles)
            if k is None:
                continue
            if k in out:
                have = {pr[:3] for pr in out[k].provenance}
                out[k].provenance.extend(pr for pr in c.provenance if pr[:3] not in have)
                continue
            c.key = k
            c.inchikey14 = inchikey14(c.smiles)
            out[k] = c
        self.timing["keys_s"] += time.time() - t0
        return list(out.values())


_IK14: dict = {}


def inchikey14(smiles: str) -> str | None:
    """The InChIKey's first block of a SMILES as drawn (no tautomer canonicalisation): the pool's own key, which the
    metric key equals for 98.4 % of molecules (README.md)."""
    if smiles in _IK14:
        return _IK14[smiles]
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    m = Chem.MolFromSmiles(smiles)
    k = None
    if m is not None:
        try:
            k = Chem.MolToInchiKey(m)[:14] or None
        except Exception:  # noqa: BLE001
            k = None
    _IK14[smiles] = k
    return k


def drop_pool_rows(cands: list[Candidate], pool_keys, forbidden=frozenset()) -> tuple[list[Candidate], int]:
    """(the candidates that are not pool rows, how many were dropped): a candidate whose metric key or InChIKey first block
    is in `pool_keys` and not in `forbidden` (the benchmark's class 3 hides the answers and their aliases from the pool:
    those are not rows the run may propose) is left to the pool."""
    visible = set(pool_keys) - set(forbidden)
    out = [c for c in cands if c.key not in visible and c.inchikey14 not in visible]
    return out, len(cands) - len(out)


def pool_keys_near(pool_path, masses, ppm: float = 1.0, log=None) -> np.ndarray:
    """The keys of the pool rows (tiers A and B) within `ppm` of any of `masses` (a candidate's composition fixes its exact
    mass, so its pool rows, if any, lie at that mass): pool/windows.py's streaming reader."""
    from pool.windows import read_windows
    masses = np.asarray(sorted(set(float(m) for m in masses)), np.float64)
    if len(masses) == 0:
        return np.zeros(0, object)
    t = read_windows(pool_path, masses, ppm, tiers="AB", columns=("molecule_key", "exact_mass", "tier"), log=log)
    return np.asarray(t.column("molecule_key").to_pylist(), object)


def pool_rows_near(pool_path, masses, ppm: float = 1.0, log=None) -> dict:
    """{pool key: [its rows' exact masses]} of the pool rows (tiers A and B) within `ppm` of any of `masses`: the evidence
    of predict.class3.channel.select's pool-row check, which counts a row only at the candidate's own mass (a key of
    another protonation state at another mass is not a row the pool's window would propose)."""
    from pool.windows import read_windows
    masses = np.asarray(sorted(set(float(m) for m in masses)), np.float64)
    out: dict = {}
    if len(masses) == 0:
        return out
    t = read_windows(pool_path, masses, ppm, tiers="AB", columns=("molecule_key", "exact_mass", "tier"), log=log)
    for k, m in zip(t.column("molecule_key").to_pylist(), t.column("exact_mass").to_numpy()):
        out.setdefault(k, []).append(float(m))
    return out


def is_pool_row(key, mass: float, pool_rows, ppm: float = 1.0) -> bool:
    """Whether `key` is a pool row at `mass` (within `ppm`): `pool_rows` maps keys to their rows' masses (pool_rows_near);
    a plain set of keys (a test's) counts at any mass."""
    if key is None or key not in pool_rows:
        return False
    if not isinstance(pool_rows, dict):
        return True
    return any(abs(m - mass) <= ppm * 1e-6 * mass for m in pool_rows[key])

