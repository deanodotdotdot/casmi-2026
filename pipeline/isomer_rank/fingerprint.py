"""The contrastive ranker's structure features: Morgan count fingerprints (radius 2, 4,096 bits, count simulation on,
chirality off) from SMILES with RDKit's fingerprint generator, sparse (indices and counts, uint16, sorted by index), and
densified with log1p of the counts. Copied on 11 November 2026 from the archive's legacy-pipeline/ranker/structures.py
(`_generator`, `_parse`, `_fingerprint_of`, `densify` and FingerprintSet.dense_rows' arithmetic); its cache files and
exact masses are left out. A SMILES RDKit cannot parse has no fingerprint and is reported, never zeroed.

The only module of the stage that imports RDKit at run time, and only inside the functions: the stage imports it only
for a set of weights with the ranker's cosine. `fingerprints` spreads the parsing over worker processes (spawned, so that they share nothing with a
process that has imported torch).
"""
from __future__ import annotations

from multiprocessing import get_context

import numpy as np

FP_BITS, FP_RADIUS = 4096, 2
CHUNK = 4000  # SMILES per task of the worker pool
_GEN = None


def available() -> bool:
    """Whether RDKit can be imported (looked for here, the one module of the stage that imports it)."""
    import importlib.util
    return importlib.util.find_spec("rdkit") is not None


def _generator():
    global _GEN
    if _GEN is None:
        from rdkit import RDLogger
        from rdkit.Chem import rdFingerprintGenerator
        RDLogger.DisableLog("rdApp.*")
        _GEN = rdFingerprintGenerator.GetMorganGenerator(radius=FP_RADIUS, fpSize=FP_BITS, countSimulation=True, includeChirality=False)
    return _GEN


def strip_stereo_smiles(smiles: str) -> str | None:
    r"""Canonical stereo-free SMILES (`Chem.RemoveStereochemistry` + `RemoveHs` + `isomericSmiles=False, canonical=True`), or None."""
    from rdkit import Chem
    if not isinstance(smiles, str) or not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    mol = Chem.RemoveHs(mol)
    try:
        return Chem.MolToSmiles(mol, isomericSmiles=False, canonical=True)
    except Exception:  # noqa: BLE001
        return None


def _parse(smiles: str, *, strip_stereo: bool = False):
    from rdkit import Chem
    if not isinstance(smiles, str) or not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or not strip_stereo:
        return mol
    Chem.RemoveStereochemistry(mol)
    mol = Chem.RemoveHs(mol)
    try:
        canon = Chem.MolToSmiles(mol, isomericSmiles=False, canonical=True)
    except Exception:  # noqa: BLE001
        return None
    if canon != smiles:
        mol = Chem.MolFromSmiles(canon)
        if mol is None:
            return None
        Chem.RemoveStereochemistry(mol)
        mol = Chem.RemoveHs(mol)
    return mol


def fingerprint(smiles: str, *, strip_stereo: bool = False) -> tuple[np.ndarray, np.ndarray] | None:
    """(indices, counts) of the Morgan count fingerprint, both uint16 and sorted by index; None when RDKit cannot parse."""
    mol = _parse(smiles, strip_stereo=strip_stereo)
    if mol is None:
        return None
    nz = _generator().GetCountFingerprint(mol).GetNonzeroElements()
    keys = sorted(nz)
    idx = np.fromiter(keys, dtype=np.uint16, count=len(keys))
    cnt = np.fromiter((min(nz[i], 65535) for i in keys), dtype=np.uint16, count=len(keys))
    return idx, cnt


def _chunk(smiles: list[str], *, strip_stereo: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(lengths (-1: no fingerprint), indices, counts) of a list of SMILES, concatenated."""
    lens, idx, cnt = np.empty(len(smiles), np.int32), [], []
    for i, s in enumerate(smiles):
        fp = fingerprint(s, strip_stereo=strip_stereo)
        if fp is None:
            lens[i] = -1
            continue
        lens[i] = len(fp[0])
        idx.append(fp[0])
        cnt.append(fp[1])
    return lens, (np.concatenate(idx) if idx else np.zeros(0, np.uint16)), (np.concatenate(cnt) if cnt else np.zeros(0, np.uint16))


def _chunk_strip_stereo(smiles: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return _chunk(smiles, strip_stereo=True)


class Sparse:
    """Fingerprints of a list of SMILES, in its order: row i's indices and counts at offsets[i]:offsets[i + 1]; `ok`
    False (and no entries) where RDKit could not parse."""

    def __init__(self, lens: np.ndarray, idx: np.ndarray, cnt: np.ndarray):
        self.ok = lens >= 0
        self.offsets = np.r_[0, np.cumsum(np.maximum(lens, 0))].astype(np.int64)
        self.idx, self.cnt = idx, cnt

    def __len__(self) -> int:
        return len(self.ok)

    def dense(self, start: int = 0, stop: int | None = None) -> np.ndarray:
        """(stop - start, FP_BITS) float32 with log1p of the counts (rows without a fingerprint all zero)."""
        stop = len(self) if stop is None else stop
        out = np.zeros((stop - start, FP_BITS), np.float32)
        a, b = self.offsets[start], self.offsets[stop]
        rows = np.repeat(np.arange(stop - start), np.diff(self.offsets[start:stop + 1]))
        out[rows, self.idx[a:b].astype(np.int64)] = np.log1p(self.cnt[a:b].astype(np.float32))
        return out


def _join(parts) -> Sparse:
    if not parts:
        return Sparse(np.zeros(0, np.int32), np.zeros(0, np.uint16), np.zeros(0, np.uint16))
    return Sparse(np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]), np.concatenate([p[2] for p in parts]))


class _Result:
    """A submitted list's fingerprints: computed already, or pending in the pool."""

    def __init__(self, done: Sparse | None = None, pending=None):
        self.done, self.pending = done, pending

    def get(self) -> Sparse:
        if self.done is None:
            self.done, self.pending = _join(self.pending.get()), None
        return self.done


class Workers:
    """A pool of `processes` spawned workers (none for one: everything in this process), or direct
    `pipeline.fast_chem.batch_ens4_fingerprints` OpenMP execution when available and `strip_stereo=False`.
    `submit(smiles)` starts the fingerprints of a list and returns a handle whose `get()` gives its Sparse,
    so the next list can be fingerprinted while the caller embeds the last one. Use as a context manager."""

    def __init__(self, processes: int = 1, *, strip_stereo: bool = False):
        self.processes = max(1, int(processes))
        self.strip_stereo = bool(strip_stereo)
        self._use_fast_chem = False
        if not self.strip_stereo:
            try:
                from pipeline import fast_chem

                self._use_fast_chem = fast_chem.is_available()
            except Exception:  # noqa: BLE001
                self._use_fast_chem = False
        self.pool = (
            None
            if (self._use_fast_chem or self.processes <= 1)
            else get_context("spawn").Pool(self.processes)
        )

    def submit(self, smiles: list[str]) -> "_Result":
        if self._use_fast_chem:
            try:
                from pipeline import fast_chem

                nt = fast_chem.default_n_threads(self.processes if self.processes > 1 else None)
                lens, idx, cnt = fast_chem.batch_ens4_fingerprints(smiles, n_threads=nt)
                return _Result(done=Sparse(lens, idx, cnt))
            except Exception:  # noqa: BLE001
                self._use_fast_chem = False
        chunks = [smiles[i:i + CHUNK] for i in range(0, len(smiles), CHUNK)]
        fn = _chunk_strip_stereo if self.strip_stereo else _chunk
        if self.pool is None or len(chunks) < 2:
            return _Result(done=_join([fn(c) for c in chunks]))
        return _Result(pending=self.pool.map_async(fn, chunks, chunksize=1))

    def close(self) -> None:
        if self.pool is not None:
            self.pool.close()
            self.pool.join()
            self.pool = None

    def __enter__(self) -> "Workers":
        return self

    def __exit__(self, *exc) -> None:
        if self.pool is not None:
            self.pool.terminate()
            self.pool.join()
            self.pool = None


def fingerprints(smiles: list[str], processes: int = 1, *, strip_stereo: bool = False) -> Sparse:
    """The fingerprints of `smiles` in order, computed on `processes` spawned workers (in this process for one, or for
    fewer than two chunks of SMILES)."""
    with Workers(processes, strip_stereo=strip_stereo) as w:
        return w.submit(smiles).get()


def densify(idx: np.ndarray, cnt: np.ndarray, bits: int = FP_BITS) -> np.ndarray:
    """One dense float32 vector with log1p of the counts (the archive's densify)."""
    out = np.zeros(bits, np.float32)
    out[idx.astype(np.int64)] = np.log1p(cnt.astype(np.float32))
    return out


# ---------------------------------------------------------------------------------------------------
# Ranker v3 Hybrid Structure Features:
#   Morgan r=2 (4096 count) + Morgan r=3 (2048 count) + MACCS (167 bit) + 56 RDKit continuous descriptors
# ---------------------------------------------------------------------------------------------------

HYBRID_FP_R2_BITS = 4096
HYBRID_FP_R3_BITS = 2048
HYBRID_FP_BITS = HYBRID_FP_R2_BITS + HYBRID_FP_R3_BITS  # 6144
HYBRID_MACCS_BITS = 167
HYBRID_MACCS_BYTES = (HYBRID_MACCS_BITS + 7) // 8  # 21
HYBRID_DESC_DIM = 56
HYBRID_TOTAL_DIM = HYBRID_FP_BITS + HYBRID_MACCS_BITS + HYBRID_DESC_DIM  # 6367
HYBRID_CHUNK = 1000  # smaller chunks balance multicore RDKit load across 4-32 cores

HYBRID_DESC_NAMES: tuple[str, ...] = (
    # Physicochemical (10)
    "exact_mol_wt", "tpsa", "crippen_logp", "crippen_mr", "labute_asa",
    "num_hbd", "num_hba", "num_rotatable_bonds", "fraction_csp3", "num_amide_bonds",
    # Ring & aromaticity topology (16)
    "num_rings", "num_arom_rings", "num_aliph_rings", "num_sat_rings",
    "num_heterocycles", "num_arom_heterocycles", "num_aliph_heterocycles", "num_sat_heterocycles",
    "num_spiro_atoms", "num_bridgehead_atoms",
    "n_ring3", "n_ring4", "n_ring5", "n_ring6", "n_ring7p", "fused_ring_atom_frac",
    # Stereochemistry & graph shape (7)
    "num_stereo_centers", "num_unspec_stereo_centers", "specified_stereo_frac",
    "chi0v", "kappa1", "kappa2", "hall_kier_alpha",
    # Murcko scaffold topology (4)
    "murcko_heavy_frac", "murcko_ring_count", "murcko_arom_ring_count", "sidechain_heavy_frac",
    # Elemental & bonding composition (10)
    "log1p_heavy", "frac_C", "frac_N", "frac_O", "frac_S", "frac_P", "frac_halogen",
    "arom_atom_frac", "ring_atom_frac", "formal_charge_abs",
    # Natural-product & functional-group topology proxies (9)
    "n_hydroxyl", "n_carbonyl", "n_carboxyl_ester", "n_ether_O", "n_sugar_like_ring",
    "n_basic_N", "n_double_nonarom", "n_triple_bonds", "degree_branching_frac",
)
assert len(HYBRID_DESC_NAMES) == HYBRID_DESC_DIM

_GEN_R3 = None
_LOG1P_LUT = np.log1p(np.arange(65536, dtype=np.float32))


def _generator_r3():
    global _GEN_R3
    if _GEN_R3 is None:
        from rdkit import RDLogger
        from rdkit.Chem import rdFingerprintGenerator
        RDLogger.DisableLog("rdApp.*")
        _GEN_R3 = rdFingerprintGenerator.GetMorganGenerator(
            radius=3, fpSize=HYBRID_FP_R3_BITS, countSimulation=True, includeChirality=False
        )
    return _GEN_R3


def _hybrid_descriptors_of(mol, *, strip_stereo: bool = False) -> np.ndarray:
    """Compute 56 finite pre-scaled physicochemical, ring, stereo, Murcko, elemental & NP topology features.

    When `strip_stereo=True`, `num_unspec_stereo_centers` and `specified_stereo_frac` (descriptors that depend on
    `@`/`@@` annotations) are explicitly zeroed while `num_stereo_centers` retains the purely 2D topological potential
    stereocenter count on the stereo-stripped canonical molecule.
    """
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    from rdkit.Chem.Scaffolds import MurckoScaffold

    n_heavy = max(mol.GetNumHeavyAtoms(), 1)
    inv_heavy = 1.0 / float(n_heavy)
    logp, mr = rdMolDescriptors.CalcCrippenDescriptors(mol)
    wt = rdMolDescriptors.CalcExactMolWt(mol)
    tpsa = rdMolDescriptors.CalcTPSA(mol)
    asa = rdMolDescriptors.CalcLabuteASA(mol)
    hbd = rdMolDescriptors.CalcNumHBD(mol)
    hba = rdMolDescriptors.CalcNumHBA(mol)
    rot = rdMolDescriptors.CalcNumRotatableBonds(mol)
    fsp3 = rdMolDescriptors.CalcFractionCSP3(mol)
    amides = rdMolDescriptors.CalcNumAmideBonds(mol)

    n_rings = rdMolDescriptors.CalcNumRings(mol)
    n_arom_rings = rdMolDescriptors.CalcNumAromaticRings(mol)
    n_aliph_rings = rdMolDescriptors.CalcNumAliphaticRings(mol)
    n_sat_rings = rdMolDescriptors.CalcNumSaturatedRings(mol)
    n_het = rdMolDescriptors.CalcNumHeterocycles(mol)
    n_arom_het = rdMolDescriptors.CalcNumAromaticHeterocycles(mol)
    n_aliph_het = rdMolDescriptors.CalcNumAliphaticHeterocycles(mol)
    n_sat_het = rdMolDescriptors.CalcNumSaturatedHeterocycles(mol)
    n_spiro = rdMolDescriptors.CalcNumSpiroAtoms(mol)
    n_bridge = rdMolDescriptors.CalcNumBridgeheadAtoms(mol)

    ri = mol.GetRingInfo()
    atom_rings = ri.AtomRings()
    r3 = r4 = r5 = r6 = r7p = 0
    atom_ring_mem = [0] * mol.GetNumAtoms()
    for ring in atom_rings:
        rl = len(ring)
        if rl == 3:
            r3 += 1
        elif rl == 4:
            r4 += 1
        elif rl == 5:
            r5 += 1
        elif rl == 6:
            r6 += 1
        elif rl >= 7:
            r7p += 1
        for a_idx in ring:
            atom_ring_mem[a_idx] += 1
    fused_atoms = sum(1 for c in atom_ring_mem if c >= 2)

    n_stereo = rdMolDescriptors.CalcNumAtomStereoCenters(mol)
    if strip_stereo:
        n_unspec = 0
        spec_stereo_frac = 0.0
    else:
        n_unspec = rdMolDescriptors.CalcNumUnspecifiedAtomStereoCenters(mol)
        spec_stereo_frac = float(max(n_stereo - n_unspec, 0)) / float(max(n_stereo, 1))
    chi0v = rdMolDescriptors.CalcChi0v(mol)
    kappa1 = rdMolDescriptors.CalcKappa1(mol)
    kappa2 = rdMolDescriptors.CalcKappa2(mol)
    hk_alpha = rdMolDescriptors.CalcHallKierAlpha(mol)

    try:
        scaf = MurckoScaffold.GetScaffoldForMol(mol)
        m_heavy = scaf.GetNumHeavyAtoms() if scaf is not None else 0
        m_rings = rdMolDescriptors.CalcNumRings(scaf) if m_heavy > 0 else 0
        m_arom_rings = rdMolDescriptors.CalcNumAromaticRings(scaf) if m_heavy > 0 else 0
    except Exception:
        m_heavy = 0
        m_rings = 0
        m_arom_rings = 0

    n_c = n_n = n_o = n_s = n_p = n_hal = 0
    n_arom_atoms = n_ring_atoms = n_branch = 0
    fc_abs = 0
    n_hydroxyl = n_ether_o = n_basic_n = 0
    n_carbonyl = n_carboxyl_ester = n_double_nonarom = n_triple = 0

    bt_double = Chem.BondType.DOUBLE
    bt_triple = Chem.BondType.TRIPLE
    bt_single = Chem.BondType.SINGLE

    # Fast single-pass atom & neighbor topology inspection
    atoms = mol.GetAtoms()
    exo_o_attached = [False] * mol.GetNumAtoms()
    for atom in atoms:
        z = atom.GetAtomicNum()
        if z == 1:
            continue
        if z == 6:
            n_c += 1
        elif z == 7:
            n_n += 1
        elif z == 8:
            n_o += 1
        elif z == 16:
            n_s += 1
        elif z == 15:
            n_p += 1
        elif z in (9, 17, 35, 53):
            n_hal += 1

        is_arom = atom.GetIsAromatic()
        if is_arom:
            n_arom_atoms += 1
        in_ring = atom.IsInRing()
        if in_ring:
            n_ring_atoms += 1
        deg = atom.GetDegree()
        if deg >= 3:
            n_branch += 1
        fc_abs += abs(atom.GetFormalCharge())

        if z == 8:
            th = atom.GetTotalNumHs()
            if deg == 1 and th >= 1:
                n_hydroxyl += 1
            elif deg == 2 and th == 0 and not is_arom:
                n_ether_o += 1
            if not in_ring:
                for nb in atom.GetNeighbors():
                    if nb.GetAtomicNum() == 6 and nb.IsInRing():
                        exo_o_attached[nb.GetIdx()] = True
        elif z == 6:
            has_dbl_o = False
            has_sgl_o = False
            for bond in atom.GetBonds():
                other = bond.GetOtherAtom(atom)
                if other.GetAtomicNum() == 8:
                    bt = bond.GetBondType()
                    if bt == bt_double:
                        has_dbl_o = True
                    elif bt == bt_single:
                        has_sgl_o = True
            if has_dbl_o:
                n_carbonyl += 1
                if has_sgl_o:
                    n_carboxyl_ester += 1
        elif z == 7 and not is_arom:
            # Exclude amide N (bonded to C=O) for basic amine proxy
            is_amide_n = False
            for nb in atom.GetNeighbors():
                if nb.GetAtomicNum() == 6:
                    for b2 in nb.GetBonds():
                        if b2.GetBondType() == bt_double and b2.GetOtherAtom(nb).GetAtomicNum() == 8:
                            is_amide_n = True
                            break
                if is_amide_n:
                    break
            if not is_amide_n:
                n_basic_n += 1

    for bond in mol.GetBonds():
        if bond.GetIsAromatic():
            continue
        bt = bond.GetBondType()
        if bt == bt_double:
            n_double_nonarom += 1
        elif bt == bt_triple:
            n_triple += 1

    # Sugar-like ring proxy: 5- or 6-membered non-aromatic ring with exactly 1 ring O and >= 2 exocyclic O attachments
    n_sugar_ring = 0
    for ring in atom_rings:
        rl = len(ring)
        if rl not in (5, 6):
            continue
        ring_o = 0
        ring_arom = False
        exo_o_cnt = 0
        for a_idx in ring:
            at = mol.GetAtomWithIdx(a_idx)
            if at.GetIsAromatic():
                ring_arom = True
                break
            if at.GetAtomicNum() == 8:
                ring_o += 1
            elif exo_o_attached[a_idx]:
                exo_o_cnt += 1
        if not ring_arom and ring_o == 1 and exo_o_cnt >= 2:
            n_sugar_ring += 1

    vec = np.array([
        wt / 500.0,
        tpsa / 150.0,
        logp / 5.0,
        mr / 150.0,
        asa / 200.0,
        hbd / 10.0,
        hba / 15.0,
        rot / 15.0,
        fsp3,
        amides / 5.0,
        n_rings / 8.0,
        n_arom_rings / 5.0,
        n_aliph_rings / 6.0,
        n_sat_rings / 6.0,
        n_het / 5.0,
        n_arom_het / 4.0,
        n_aliph_het / 5.0,
        n_sat_het / 5.0,
        n_spiro / 3.0,
        n_bridge / 6.0,
        r3 / 4.0,
        r4 / 4.0,
        r5 / 6.0,
        r6 / 6.0,
        r7p / 4.0,
        fused_atoms * inv_heavy,
        n_stereo / 10.0,
        n_unspec / 10.0,
        spec_stereo_frac,
        chi0v / 25.0,
        kappa1 / 30.0,
        kappa2 / 15.0,
        hk_alpha / 5.0,
        m_heavy * inv_heavy,
        m_rings / 8.0,
        m_arom_rings / 5.0,
        max(n_heavy - m_heavy, 0) * inv_heavy,
        np.log1p(n_heavy) / 4.0,
        n_c * inv_heavy,
        n_n * inv_heavy,
        n_o * inv_heavy,
        n_s * inv_heavy,
        n_p * inv_heavy,
        n_hal * inv_heavy,
        n_arom_atoms * inv_heavy,
        n_ring_atoms * inv_heavy,
        fc_abs / 3.0,
        n_hydroxyl / 8.0,
        n_carbonyl / 6.0,
        n_carboxyl_ester / 5.0,
        n_ether_o / 8.0,
        n_sugar_ring / 4.0,
        n_basic_n / 5.0,
        n_double_nonarom / 6.0,
        n_triple / 3.0,
        n_branch * inv_heavy,
    ], dtype=np.float32)
    vec = np.where(np.isfinite(vec), vec, np.float32(0.0))
    return np.clip(vec, -10.0, 10.0)


def _hybrid_of_mol(mol, *, strip_stereo: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute `(r2_idx, r2_cnt, r3_idx, r3_cnt, maccs_packed_u8, desc_f32)` from one parsed RDKit Mol."""
    from rdkit.Chem import MACCSkeys

    nz2 = _generator().GetCountFingerprint(mol).GetNonzeroElements()
    k2 = sorted(nz2)
    r2_idx = np.fromiter(k2, dtype=np.uint16, count=len(k2))
    r2_cnt = np.fromiter((min(nz2[i], 65535) for i in k2), dtype=np.uint16, count=len(k2))

    nz3 = _generator_r3().GetCountFingerprint(mol).GetNonzeroElements()
    k3 = sorted(nz3)
    r3_idx = np.fromiter(k3, dtype=np.uint16, count=len(k3))
    r3_cnt = np.fromiter((min(nz3[i], 65535) for i in k3), dtype=np.uint16, count=len(k3))

    maccs_bv = MACCSkeys.GenMACCSKeys(mol)
    maccs_bits = np.zeros(HYBRID_MACCS_BITS, dtype=np.uint8)
    for b in maccs_bv.GetOnBits():
        if b < HYBRID_MACCS_BITS:
            maccs_bits[b] = 1
    maccs_packed = np.packbits(maccs_bits)  # (21,) uint8

    desc = _hybrid_descriptors_of(mol, strip_stereo=strip_stereo)
    return r2_idx, r2_cnt, r3_idx, r3_cnt, maccs_packed, desc


def hybrid_features(smiles: str, *, strip_stereo: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Compute hybrid structure features for one SMILES; None when RDKit cannot parse."""
    mol = _parse(smiles, strip_stereo=strip_stereo)
    if mol is None:
        return None
    return _hybrid_of_mol(mol, strip_stereo=strip_stereo)


def _hybrid_chunk(smiles: list[str], *, strip_stereo: bool = False):
    n = len(smiles)
    r2_lens = np.full(n, -1, dtype=np.int32)
    r3_lens = np.zeros(n, dtype=np.int32)
    r2_idx_l, r2_cnt_l, r3_idx_l, r3_cnt_l = [], [], [], []
    maccs = np.zeros((n, HYBRID_MACCS_BYTES), dtype=np.uint8)
    desc = np.zeros((n, HYBRID_DESC_DIM), dtype=np.float32)
    for i, s in enumerate(smiles):
        res = hybrid_features(s, strip_stereo=strip_stereo)
        if res is None:
            continue
        i2, c2, i3, c3, mp, dv = res
        r2_lens[i] = len(i2)
        r3_lens[i] = len(i3)
        r2_idx_l.append(i2)
        r2_cnt_l.append(c2)
        r3_idx_l.append(i3)
        r3_cnt_l.append(c3)
        maccs[i] = mp
        desc[i] = dv
    empty_u16 = np.zeros(0, dtype=np.uint16)
    return (
        r2_lens,
        np.concatenate(r2_idx_l) if r2_idx_l else empty_u16,
        np.concatenate(r2_cnt_l) if r2_cnt_l else empty_u16,
        r3_lens,
        np.concatenate(r3_idx_l) if r3_idx_l else empty_u16,
        np.concatenate(r3_cnt_l) if r3_cnt_l else empty_u16,
        maccs,
        desc,
    )


def _hybrid_chunk_strip_stereo(smiles: list[str]):
    return _hybrid_chunk(smiles, strip_stereo=True)


class HybridSparse:
    """Compact hybrid structure features for a list of SMILES, matching `Sparse`'s `.ok` / `len()` / `.dense()` API.

    Also provides `.dense_r2(start, stop)` returning bit-exact legacy 4,096-d Morgan r=2 features so mixed ensembles
    of legacy `FingerprintEncoder` and v3 `HybridStructureEncoder` parse SMILES only once.
    """

    def __init__(
        self,
        r2_lens: np.ndarray,
        r2_idx: np.ndarray,
        r2_cnt: np.ndarray,
        r3_lens: np.ndarray,
        r3_idx: np.ndarray,
        r3_cnt: np.ndarray,
        maccs: np.ndarray,
        desc: np.ndarray,
    ):
        self.ok = r2_lens >= 0
        self.r2_offsets = np.r_[0, np.cumsum(np.maximum(r2_lens, 0))].astype(np.int64)
        self.r2_idx, self.r2_cnt = r2_idx, r2_cnt
        self.r3_offsets = np.r_[0, np.cumsum(np.maximum(r3_lens, 0))].astype(np.int64)
        self.r3_idx, self.r3_cnt = r3_idx, r3_cnt
        self.maccs = maccs  # (N, 21) uint8 packed bits
        self.desc = desc  # (N, 56) float32

    def __len__(self) -> int:
        return len(self.ok)

    def dense_r2(self, start: int = 0, stop: int | None = None) -> np.ndarray:
        """(stop - start, 4096) float32 bit-identical to `Sparse.dense(start, stop)`."""
        stop = len(self) if stop is None else stop
        out = np.zeros((stop - start, HYBRID_FP_R2_BITS), np.float32)
        a, b = self.r2_offsets[start], self.r2_offsets[stop]
        if b > a:
            rows = np.repeat(np.arange(stop - start), np.diff(self.r2_offsets[start : stop + 1]))
            out[rows, self.r2_idx[a:b].astype(np.int64)] = np.log1p(self.r2_cnt[a:b].astype(np.float32))
        return out

    def dense(self, start: int = 0, stop: int | None = None) -> np.ndarray:
        """(stop - start, HYBRID_TOTAL_DIM=6367) float32: [r2(4096) | r3(2048) | MACCS(167) | desc(56)]."""
        stop = len(self) if stop is None else stop
        m = stop - start
        out = np.zeros((m, HYBRID_TOTAL_DIM), np.float32)
        if m == 0:
            return out
        a2, b2 = self.r2_offsets[start], self.r2_offsets[stop]
        if b2 > a2:
            rows2 = np.repeat(np.arange(m), np.diff(self.r2_offsets[start : stop + 1]))
            out[rows2, self.r2_idx[a2:b2].astype(np.int64)] = _LOG1P_LUT[self.r2_cnt[a2:b2]]
        a3, b3 = self.r3_offsets[start], self.r3_offsets[stop]
        if b3 > a3:
            rows3 = np.repeat(np.arange(m), np.diff(self.r3_offsets[start : stop + 1]))
            out[rows3, HYBRID_FP_R2_BITS + self.r3_idx[a3:b3].astype(np.int64)] = _LOG1P_LUT[self.r3_cnt[a3:b3]]
        out[:, HYBRID_FP_BITS : HYBRID_FP_BITS + HYBRID_MACCS_BITS] = np.unpackbits(
            self.maccs[start:stop], axis=1, count=HYBRID_MACCS_BITS
        ).astype(np.float32)
        out[:, HYBRID_FP_BITS + HYBRID_MACCS_BITS :] = self.desc[start:stop]
        return out

    def dense_rows(self, positions: np.ndarray) -> np.ndarray:
        """(len(positions), HYBRID_TOTAL_DIM) float32 for arbitrary row indices (used in training)."""
        pos = np.asarray(positions, dtype=np.int64)
        m = len(pos)
        out = np.zeros((m, HYBRID_TOTAL_DIM), np.float32)
        if m == 0:
            return out
        # r2
        s2 = self.r2_offsets[pos]
        l2 = self.r2_offsets[pos + 1] - s2
        e2 = np.cumsum(l2)
        if len(e2) and e2[-1] > 0:
            src2 = np.repeat(s2 - (e2 - l2), l2) + np.arange(int(e2[-1]), dtype=np.int64)
            rows2 = np.repeat(np.arange(m, dtype=np.int64), l2)
            out[rows2, self.r2_idx[src2].astype(np.int64)] = _LOG1P_LUT[self.r2_cnt[src2]]
        # r3
        s3 = self.r3_offsets[pos]
        l3 = self.r3_offsets[pos + 1] - s3
        e3 = np.cumsum(l3)
        if len(e3) and e3[-1] > 0:
            src3 = np.repeat(s3 - (e3 - l3), l3) + np.arange(int(e3[-1]), dtype=np.int64)
            rows3 = np.repeat(np.arange(m, dtype=np.int64), l3)
            out[rows3, HYBRID_FP_R2_BITS + self.r3_idx[src3].astype(np.int64)] = _LOG1P_LUT[self.r3_cnt[src3]]
        # maccs + desc
        out[:, HYBRID_FP_BITS : HYBRID_FP_BITS + HYBRID_MACCS_BITS] = np.unpackbits(
            self.maccs[pos], axis=1, count=HYBRID_MACCS_BITS
        ).astype(np.float32)
        out[:, HYBRID_FP_BITS + HYBRID_MACCS_BITS :] = self.desc[pos]
        return out


def _join_hybrid(parts) -> HybridSparse:
    if not parts:
        return HybridSparse(
            np.zeros(0, np.int32), np.zeros(0, np.uint16), np.zeros(0, np.uint16),
            np.zeros(0, np.int32), np.zeros(0, np.uint16), np.zeros(0, np.uint16),
            np.zeros((0, HYBRID_MACCS_BYTES), np.uint8), np.zeros((0, HYBRID_DESC_DIM), np.float32),
        )
    return HybridSparse(
        np.concatenate([p[0] for p in parts]),
        np.concatenate([p[1] for p in parts]),
        np.concatenate([p[2] for p in parts]),
        np.concatenate([p[3] for p in parts]),
        np.concatenate([p[4] for p in parts]),
        np.concatenate([p[5] for p in parts]),
        np.concatenate([p[6] for p in parts], axis=0),
        np.concatenate([p[7] for p in parts], axis=0),
    )


class _HybridResult:
    def __init__(self, done: HybridSparse | None = None, pending=None):
        self.done, self.pending = done, pending

    def get(self) -> HybridSparse:
        if self.done is None:
            self.done, self.pending = _join_hybrid(self.pending.get()), None
        return self.done


def _init_hybrid_worker() -> None:
    import os
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")


class HybridWorkers:
    """Spawned worker pool computing `HybridSparse` features (mirrors `Workers` API)."""

    def __init__(self, processes: int = 1, *, strip_stereo: bool = False):
        self.processes = max(1, int(processes))
        self.strip_stereo = bool(strip_stereo)
        self.pool = (
            get_context("spawn").Pool(self.processes, initializer=_init_hybrid_worker)
            if self.processes > 1
            else None
        )

    def submit(self, smiles: list[str]) -> _HybridResult:
        chunks = [smiles[i : i + HYBRID_CHUNK] for i in range(0, len(smiles), HYBRID_CHUNK)]
        fn = _hybrid_chunk_strip_stereo if self.strip_stereo else _hybrid_chunk
        if self.pool is None or len(chunks) < 2:
            return _HybridResult(done=_join_hybrid([fn(c) for c in chunks]))
        return _HybridResult(pending=self.pool.map_async(fn, chunks, chunksize=1))

    def close(self) -> None:
        if self.pool is not None:
            self.pool.close()
            self.pool.join()
            self.pool = None

    def __enter__(self) -> "HybridWorkers":
        return self

    def __exit__(self, *exc) -> None:
        if self.pool is not None:
            self.pool.terminate()
            self.pool.join()
            self.pool = None


def hybrid_fingerprints(
    smiles: list[str],
    processes: int = 1,
    *,
    strip_stereo: bool = False,
    log=None,
    label: str = "hybrid_fingerprints",
    log_every_s: float = 20.0,
) -> HybridSparse:
    """Compute `HybridSparse` features for `smiles` in order using `processes` spawned workers."""
    import time as _time

    n = len(smiles)
    if n == 0:
        return _join_hybrid([])
    if log is None or n <= HYBRID_CHUNK * 4:
        with HybridWorkers(processes, strip_stereo=strip_stereo) as w:
            return w.submit(smiles).get()

    chunks = [smiles[i : i + HYBRID_CHUNK] for i in range(0, n, HYBRID_CHUNK)]
    fn = _hybrid_chunk_strip_stereo if strip_stereo else _hybrid_chunk
    t0 = _time.monotonic()
    t_last = t0
    done = 0
    parts = []
    with HybridWorkers(processes, strip_stereo=strip_stereo) as w:
        it = (
            (fn(c) for c in chunks)
            if (w.pool is None or len(chunks) < 2)
            else w.pool.imap(fn, chunks, chunksize=1)
        )
        for part in it:
            parts.append(part)
            done += len(part[0])
            now = _time.monotonic()
            if (now - t_last) >= log_every_s or done >= n:
                rate = done / max(now - t0, 1e-6)
                log(f"{label}: {done:,}/{n:,} SMILES ({100.0 * done / n:.1f}%, {rate:,.0f}/s, {now - t0:.1f}s)")
                t_last = now
    return _join_hybrid(parts)
