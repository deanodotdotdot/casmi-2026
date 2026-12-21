"""1-step biosynthetic derivative enumeration over COCONUT parents (curated SMIRKS + mined COCONUT 1-cut MMPs).

For one parent (stereo-free, uncharged, single component) `enumerate_parent()` applies
  - every curated 1-step reaction of `virtual_np_grounded.CURATED_REACTIONS` (exact formula conservation:
    child = parent + the reaction's delta; RDKit sanitization; single component; GLACIER simulability), and
  - the mined COCONUT 1-cut MMP transforms of `coconut_mmp_lib.json` (r_swap and r_del on the parent's own 1-cut
    fragments, h_add on symmetry-unique H-bearing sites), each checked for exact formula conservation
    (child = parent + the transform's delta) and the MMP chemical-sanity rules of `mmp_edit_gen`.
Every child must also: be neutral, use only the 10 competition elements, weigh 150-1,200 Da, pass `simulable_smiles`
for both `[M+H]+` and `[M-H]-`, carry no new unstable motif (peroxide, gem-diol, cumulene, ...) and differ from the
parent. Children are ranked within the parent by a round robin over transform families (so the first picks of a
parent span different chemistry), and the worker returns at most `k_max` of them with their IK14, formula, mass and
Morgan-2048 bits.

Zero imports of torch here except through `pipeline.glacier.timstof.simulable_smiles` (lazy, per worker).
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from pipeline.formula import rules
from pipeline.glacier_vnp_corpus import common as C

# Fixed family order of the round robin (documented in README.md): frequent natural-product tailoring steps first,
# the data-driven COCONUT MMP families interleaved early so both sources reach every parent's first picks, rare
# chemistry last. Ties inside a family: support (curated priority / MMP count), then a stable SMILES hash.
FAMILY_ORDER: tuple[str, ...] = (
    "rxn:glycosylation", "mmp:r_swap", "rxn:methylation", "rxn:hydroxylation", "mmp:h_add", "rxn:demethylation",
    "rxn:deglycosylation", "rxn:acylation", "rxn:redox", "mmp:r_del", "rxn:methoxylation", "rxn:deoxygenation",
    "mmp:r_swap0", "rxn:hydration", "rxn:prenylation", "rxn:carboxylation", "rxn:conjugation", "rxn:chain",
    "rxn:halogenation",
)
FAMILY_RANK = {f: i for i, f in enumerate(FAMILY_ORDER)}
# Each parent draws its own family order: a weighted random permutation (Efraimidis-Spirakis keys u ** (1 / w)) seeded
# by a hash of the parent and the family, so across parents every applicable family leads in proportion to its weight
# while one parent's first picks still span different families. Weights: rough natural-product frequency.
FAMILY_WEIGHTS: dict[str, float] = {
    "rxn:glycosylation": 3.0, "mmp:r_swap": 3.0, "rxn:methylation": 3.0, "rxn:hydroxylation": 3.0, "mmp:h_add": 2.0,
    "rxn:demethylation": 2.0, "rxn:deglycosylation": 2.0, "rxn:acylation": 2.0, "rxn:redox": 2.0, "mmp:r_del": 1.5,
    "rxn:methoxylation": 1.5, "rxn:deoxygenation": 1.5, "mmp:r_swap0": 1.0, "rxn:hydration": 1.0, "rxn:prenylation": 1.0,
    "rxn:carboxylation": 1.0, "rxn:conjugation": 0.5, "rxn:chain": 0.5, "rxn:halogenation": 0.5,
}

DEFAULT_K_MAX = 6
DEFAULT_MAX_PER_RXN = 2
DEFAULT_MAX_SWAPS_PER_R1 = 4
DEFAULT_MAX_HADD = 12
DEFAULT_MAX_HADD_SITES = 2
DEFAULT_MAX_CUT_BONDS = 30
DEFAULT_MIN_MMP_COUNT = 28  # the mined library's own floor (every transform kept has count >= 28)


@dataclass
class MMPIndex:
    """The mined COCONUT MMP library indexed for formula-free application: r1 -> swaps, r1 -> deletion, h_add list."""
    swap_by_r1: dict[str, list[tuple[str, int, tuple[int, ...]]]] = field(default_factory=dict)
    del_by_r1: dict[str, tuple[int, tuple[int, ...]]] = field(default_factory=dict)
    h_add: list[tuple[str, str, int, tuple[int, ...]]] = field(default_factory=list)
    n_transforms: int = 0

    @classmethod
    def from_json(cls, path: Path | str, min_count: int = DEFAULT_MIN_MMP_COUNT) -> "MMPIndex":
        from rdkit import Chem, RDLogger

        RDLogger.DisableLog("rdApp.*")
        data = json.loads(Path(path).read_text(encoding="utf-8"))

        def canon(s: str) -> str:
            if s == "[H]":
                return s
            m = Chem.MolFromSmiles(s)
            return Chem.MolToSmiles(m, isomericSmiles=False) if m is not None else s

        swaps: dict[str, list[tuple[str, int, tuple[int, ...]]]] = defaultdict(list)
        dels: dict[str, tuple[int, tuple[int, ...]]] = {}
        adds: list[tuple[str, str, int, tuple[int, ...]]] = []
        n = 0
        for t in data["transforms"]:
            cnt = int(t["count"])
            if cnt < int(min_count):
                continue
            d = tuple(int(x) for x in t["delta"])
            r1, r2, ty = canon(str(t["r1"])), canon(str(t["r2"])), str(t["type"])
            if ty == "r_swap":
                swaps[r1].append((r2, cnt, d))
            elif ty == "r_del":
                if r1 not in dels or cnt > dels[r1][0]:
                    dels[r1] = (cnt, d)
            elif ty == "h_add":
                adds.append((str(t["attach_env"]), r2, cnt, d))
            else:
                continue
            n += 1
        for r1 in swaps:
            swaps[r1].sort(key=lambda x: (-x[1], x[0]))
        adds.sort(key=lambda x: (-x[2], x[0], x[1]))
        return cls(swap_by_r1=dict(swaps), del_by_r1=dels, h_add=adds, n_transforms=n)


@dataclass(frozen=True)
class EnumOptions:
    k_max: int = DEFAULT_K_MAX
    max_per_rxn: int = DEFAULT_MAX_PER_RXN
    max_swaps_per_r1: int = DEFAULT_MAX_SWAPS_PER_R1
    max_hadd: int = DEFAULT_MAX_HADD
    max_hadd_sites: int = DEFAULT_MAX_HADD_SITES
    max_cut_bonds: int = DEFAULT_MAX_CUT_BONDS
    min_mass: float = C.MIN_MASS
    max_mass: float = C.MAX_MASS
    use_curated: bool = True
    use_mmp: bool = True


def stable_hash(s: str) -> int:
    return int.from_bytes(hashlib.sha256(s.encode()).digest()[:8], "big")


# ------------------------------------------------------------------------------------------------ chemistry helpers

_UNSTABLE = None


def _unstable_patterns():
    global _UNSTABLE
    if _UNSTABLE is None:
        from pipeline.formula_to_isomer import mmp_edit_gen as MEG

        _UNSTABLE = MEG._get_unstable_patterns()
    return _UNSTABLE


def unstable_signature(mol) -> tuple[int, ...]:
    return tuple(len(mol.GetSubstructMatches(p)) for p in _unstable_patterns())


def neutral_counts(mol) -> np.ndarray | None:
    """10-element neutral formula counts of a sanitized molecule (None outside the elements / key range or charged)."""
    from pipeline.formula_to_isomer import virtual_np_grounded as VNG

    if sum(a.GetFormalCharge() for a in mol.GetAtoms()) != 0:
        return None
    c = VNG._mol_neutral_counts(mol)
    if c is None or not rules.valid(c.reshape(1, -1))[0]:
        return None
    return c


def prepare_parent(smiles: str):
    """Stereo-free, isotope-free, uncharged single-component parent molecule without explicit hydrogen atoms, or
    None. A deuterated entry (`[2H]`) keeps its hydrogens as graph atoms after the isotope reset, and a stereo `[H]`
    stays one after stereo removal; both change the Morgan fingerprint, so they are removed here."""
    from rdkit import Chem
    from pipeline.formula_to_isomer import virtual_np_grounded as VNG

    mol = VNG._prepare_parent_mol(smiles)
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    try:
        mol = Chem.RemoveHs(mol)
    except Exception:  # noqa: BLE001
        return None
    if any(a.GetAtomicNum() == 1 for a in mol.GetAtoms()) or len(Chem.GetMolFrags(mol)) != 1:
        return None
    return mol


def canonical_parent(smiles: str):
    """(molecule, SMILES) at the fixed point of `prepare_parent` -> stereo-free SMILES, or None when it is not stable
    within 3 rounds. The enumerator re-reads the stored parent SMILES, so the stored SMILES, its fingerprint and the
    enumerator's parent must be the same molecule graph."""
    from rdkit import Chem

    smi = smiles
    for _ in range(3):
        mol = prepare_parent(smi)
        if mol is None:
            return None
        out = Chem.MolToSmiles(mol, isomericSmiles=False)
        if out == smi:
            return mol, out
        smi = out
    return None


def _glacier_canon(smi: str) -> str | None:
    from pipeline.glacier.timstof import simulable_smiles

    c = simulable_smiles(smi, adduct="[M+H]+")
    if c is None or simulable_smiles(c, adduct="[M-H]-") is None:
        return None
    return c


# --------------------------------------------------------------------------------------------------- one parent


def _curated_products(pmol, pcounts: np.ndarray, opts: EnumOptions) -> list[tuple[str, str, str, float, tuple[int, ...]]]:
    from pipeline.formula_to_isomer import virtual_np_grounded as VNG

    out = []
    for rxn in VNG.CURATED_REACTIONS:
        target = pcounts + np.asarray(rxn.delta, dtype=np.int64)
        if (target < 0).any() or (target > rules.KEY_MAX).any():
            continue
        for smi in VNG.apply_reaction_to_mol(pmol, rxn, target, max_products=min(opts.max_per_rxn, rxn.max_products_per_parent)):
            out.append((smi, f"rxn:{rxn.name}", f"rxn:{rxn.category}", float(rxn.priority), tuple(rxn.delta)))
    return out


def _mmp_products(pmol, pcounts: np.ndarray, mmp: MMPIndex, opts: EnumOptions) -> list[tuple[str, str, str, float, tuple[int, ...]]]:
    from rdkit import Chem
    from rdkit.Chem import rdMMPA
    from pipeline.formula_to_isomer import mmp_edit_gen as MEG

    out = []
    n_heavy = pmol.GetNumHeavyAtoms()
    psmall = sum(1 for r in pmol.GetRingInfo().AtomRings() if len(r) <= 4)

    def accept(mol, label: str, fam: str, cnt: int, delta: tuple[int, ...]) -> None:
        if mol is None or not MEG._is_simulable_and_sane(mol, parent_small_rings=psmall):
            return
        c = MEG._formula_counts_mol(mol)
        if c is None or not np.array_equal(c, pcounts + np.asarray(delta, dtype=np.int64)):
            return
        out.append((Chem.MolToSmiles(mol, isomericSmiles=False), label, fam, float(cnt), delta))

    try:
        frags = rdMMPA.FragmentMol(pmol, maxCuts=1, resultsAsMols=False, maxCutBonds=int(opts.max_cut_bonds))
    except Exception:  # noqa: BLE001
        frags = []
    for _core, chains in frags:
        if not chains or "." not in chains:
            continue
        parts = chains.split(".")
        if len(parts) != 2:
            continue
        for ctx_s, r1_s in ((parts[0], parts[1]), (parts[1], parts[0])):
            for r2_s, cnt, d in mmp.swap_by_r1.get(r1_s, ())[: opts.max_swaps_per_r1]:
                fam = "mmp:r_swap0" if not any(d) else "mmp:r_swap"
                accept(MEG._stitch_context_and_rgroup(ctx_s, r2_s), f"mmp:r_swap:{r1_s}>>{r2_s}", fam, cnt, d)
            if r1_s in mmp.del_by_r1:
                mc = Chem.MolFromSmiles(ctx_s)
                if mc is not None and (mc.GetNumHeavyAtoms() - 1) >= min(4, n_heavy - 1):
                    cnt, d = mmp.del_by_r1[r1_s]
                    accept(MEG._cap_dummy_with_h(ctx_s), f"mmp:r_del:{r1_s}>>[H]", "mmp:r_del", cnt, d)
    for env, r2_s, cnt, d in mmp.h_add[: opts.max_hadd]:
        for prod in MEG._attach_rgroup_to_h_sites(pmol, r2_s, env, max_sites=opts.max_hadd_sites):
            accept(prod, f"mmp:h_add:[H]@{env}>>{r2_s}", "mmp:h_add", cnt, d)
    return out


def family_order(families: Sequence[str], seed_key: str | None) -> list[str]:
    """The parent's family order: FAMILY_ORDER when `seed_key` is None, else the seeded weighted permutation."""
    fams = sorted(set(families), key=lambda f: (FAMILY_RANK.get(f, len(FAMILY_RANK)), f))
    if seed_key is None:
        return fams

    def key(f: str) -> float:
        u = (stable_hash(f"{seed_key}|{f}") + 0.5) / 2.0**64
        return -(u ** (1.0 / FAMILY_WEIGHTS.get(f, 1.0)))

    return sorted(fams, key=lambda f: (key(f), f))


def rank_round_robin(cands: Sequence[dict[str, Any]], seed_key: str | None = None) -> list[dict[str, Any]]:
    """Order a parent's children: round robin over its families in `family_order(..., seed_key)`; inside a family the
    best support first (curated: lower priority number; MMP: higher count), then a stable SMILES hash."""
    by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in cands:
        by_fam[c["family"]].append(c)
    for fam, lst in by_fam.items():
        if fam.startswith("rxn:"):
            lst.sort(key=lambda r: (r["support"], stable_hash(r["child_smiles"])))
        else:
            lst.sort(key=lambda r: (-r["support"], stable_hash(r["child_smiles"])))
    fams = family_order(list(by_fam), seed_key)
    out: list[dict[str, Any]] = []
    depth = 0
    while True:
        added = False
        for f in fams:
            if depth < len(by_fam[f]):
                out.append(by_fam[f][depth])
                added = True
        if not added:
            break
        depth += 1
    for i, r in enumerate(out):
        r["parent_rank"] = i
    return out


def enumerate_parent(parent_smiles: str, mmp: MMPIndex | None, opts: EnumOptions = EnumOptions()) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """The first `opts.k_max` accepted 1-step children of one parent in round-robin rank order, plus counters.

    Raw products are deduplicated by canonical stereo-free SMILES (the best family/support kept, routes counted),
    ranked, and then validated lazily in rank order until `k_max` children are accepted."""
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors

    stats = {"raw": 0, "unique": 0, "validated": 0, "bad": 0, "charged_or_elements": 0, "mass_oob": 0,
             "not_simulable": 0, "same_as_parent": 0, "new_unstable": 0, "kept": 0}
    pmol = prepare_parent(parent_smiles)
    if pmol is None:
        return [], stats
    pcounts = neutral_counts(pmol)
    if pcounts is None:
        return [], stats
    psmi = Chem.MolToSmiles(pmol, isomericSmiles=False)

    raw = []
    if opts.use_curated:
        raw += _curated_products(pmol, pcounts, opts)
    if opts.use_mmp and mmp is not None:
        raw += _mmp_products(pmol, pcounts, mmp, opts)
    stats["raw"] = len(raw)

    best: dict[str, dict[str, Any]] = {}
    for smi, tid, fam, sup, delta in raw:
        if smi == psmi:
            stats["same_as_parent"] += 1
            continue
        key = (FAMILY_RANK.get(fam, 99), sup if fam.startswith("rxn:") else -sup, tid)
        prev = best.get(smi)
        if prev is None:
            best[smi] = {"child_smiles": smi, "transform_id": tid, "family": fam, "support": sup, "delta": delta,
                         "_key": key, "n_routes": 1}
        else:
            prev["n_routes"] += 1
            if key < prev["_key"]:
                prev.update({"transform_id": tid, "family": fam, "support": sup, "delta": delta, "_key": key})
    stats["unique"] = len(best)
    if not best:
        return [], stats

    pik = Chem.MolToInchiKey(pmol)[:14]
    punst = unstable_signature(pmol)
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=C.FP_BITS, includeChirality=False)
    pfp = gen.GetFingerprintAsNumPy(pmol).astype(bool)

    accepted: list[dict[str, Any]] = []
    seen_ik: set[str] = set()
    for rec in rank_round_robin(list(best.values()), seed_key=psmi):
        if len(accepted) >= int(opts.k_max):
            break
        stats["validated"] += 1
        rec.pop("_key", None)
        m = Chem.MolFromSmiles(rec["child_smiles"])
        if m is None:
            stats["bad"] += 1
            continue
        counts = neutral_counts(m)
        if counts is None:
            stats["charged_or_elements"] += 1
            continue
        mass = float(counts @ rules.MASSES)
        if not (opts.min_mass <= mass <= opts.max_mass):
            stats["mass_oob"] += 1
            continue
        if any(c > p for c, p in zip(unstable_signature(m), punst)):
            stats["new_unstable"] += 1
            continue
        gsmi = _glacier_canon(rec["child_smiles"])
        if gsmi is None:
            stats["not_simulable"] += 1
            continue
        gm = Chem.MolFromSmiles(gsmi)
        cik = Chem.MolToInchiKey(gm)[:14] if gm is not None else ""
        if not cik or cik == pik or cik in seen_ik:
            stats["same_as_parent"] += int(cik == pik)
            stats["bad"] += int(not cik)
            continue
        seen_ik.add(cik)
        cfp = gen.GetFingerprintAsNumPy(gm).astype(bool)
        union = int((pfp | cfp).sum())
        rec.update({
            "child_smiles": gsmi,
            "child_ik14": cik,
            "child_formula": rdMolDescriptors.CalcMolFormula(m),
            "child_formula_key": int(rules.pack_keys(counts.reshape(1, -1))[0]),
            "exact_mass": mass,
            "n_heavy": int(m.GetNumHeavyAtoms()),
            "source_type": "curated_rxn" if rec["family"].startswith("rxn:") else "coconut_mmp",
            "tanimoto_to_parent": float((pfp & cfp).sum() / union) if union else 0.0,
            "fp": np.packbits(cfp.astype(np.uint8), bitorder="big").tobytes(),
            "parent_smiles": psmi,
            "parent_ik14": pik,
            "delta": [int(x) for x in rec["delta"]],
            "accept_rank": len(accepted),
        })
        accepted.append(rec)
    stats["kept"] = len(accepted)
    return accepted, stats


# ------------------------------------------------------------------------------------------------- worker plumbing

_MMP: MMPIndex | None = None
_OPTS: EnumOptions = EnumOptions()


def worker_init(mmp_path: str | None, opts: EnumOptions) -> None:
    from pipeline.threading_guard import configure_worker_threads
    from rdkit import RDLogger

    configure_worker_threads(1)
    RDLogger.DisableLog("rdApp.*")
    global _MMP, _OPTS
    _MMP = MMPIndex.from_json(mmp_path) if mmp_path else None
    _OPTS = opts


def enumerate_chunk(task: tuple[int, list[str], list[str]]) -> tuple[int, list[dict[str, Any]], dict[str, int]]:
    """Worker: enumerate a chunk of parents. task = (chunk_id, parent_row_ids, parent_smiles)."""
    cid, ids, smiles = task
    rows: list[dict[str, Any]] = []
    tot: dict[str, int] = defaultdict(int)
    for pid, smi in zip(ids, smiles):
        try:
            ranked, st = enumerate_parent(smi, _MMP, _OPTS)
        except Exception:  # noqa: BLE001 - one bad parent never kills a chunk
            tot["parent_errors"] += 1
            continue
        for k, v in st.items():
            tot[k] += v
        tot["parents_with_children"] += int(bool(ranked))
        for r in ranked:
            r["parent_row"] = pid
            rows.append(r)
    tot["parents"] = len(ids)
    return cid, rows, dict(tot)
