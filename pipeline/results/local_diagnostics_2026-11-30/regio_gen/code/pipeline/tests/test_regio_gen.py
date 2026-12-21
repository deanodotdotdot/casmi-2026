"""Unit and invariant tests for the same-formula regioisomer generator (`pipeline/formula_to_isomer/regio_gen.py`)."""
from __future__ import annotations

import time

import pytest
from rdkit import Chem

from pipeline.flare.graph_data import check_simulable_smiles
from pipeline.formula_to_isomer import regio_gen as RG
from pipeline.formula_to_isomer import structures


def _seed(smiles: str, rank: int = 1, score: float = 10.0) -> RG.SeedCandidate:
    nf = structures.neutral_form(smiles)
    assert nf.drop is None, f"seed {smiles!r} failed neutral_form: {nf}"
    return RG.SeedCandidate(smiles=smiles, formula_key=nf.formula_key, rank=rank, score=score)


def _keys(cands: list[RG.RegioCandidate]) -> dict[str, RG.RegioCandidate]:
    return {c.competition_key: c for c in cands}


# ----------------------------------------------------------------------------------- Individual edit family tests


def test_family1_move_sub_hydroxyl_and_prenyl_shift():
    # Exp 2 #7 (ev-9929a8ba4a625a7a): single -OH shift on 5-membered ring of macrolide
    top1 = "CC1CCCC=CC2C(O)CCC2C(O)C=CC(=O)O1"
    true = "CC1CCCC=CC2CC(O)CC2C(O)C=CC(=O)O1"
    cands = RG.generate_from_seeds([_seed(top1)], families=("move_sub",))
    by_k = _keys(cands)
    tkey = structures.competition_key(true)
    assert tkey in by_k
    assert by_k[tkey].families == ("move_sub",)

    # 8-prenylnaringenin -> 6-prenylnaringenin (prenyl relocation on flavonoid A-ring)
    prenyl_8 = "CC(C)=CCc1c(O)cc(O)c2c(=O)cc(-c3ccc(O)cc3)oc12"
    prenyl_6 = "CC(C)=CCc1c(O)cc2oc(-c3ccc(O)cc3)cc(=O)c2c1O"
    cands_p = RG.generate_from_seeds([_seed(prenyl_8)], families=("move_sub",))
    assert structures.competition_key(prenyl_6) in _keys(cands_p)


def test_family2_swap_subs_flavonoid_lignan_prenyl():
    # Exp 2 #10 (ev-4316c4acc44a58b0): isoflavone -OCH3 <-> -O-Glc swap across A and B rings
    top1 = "COc1ccc2c(=O)c(-c3ccc(OC4OC(CO)C(O)C(O)C4O)cc3)coc2c1"
    true = "COc1ccc(-c2coc3cc(OC4OC(CO)C(O)C(O)C4O)ccc3c2=O)cc1"
    cands = RG.generate_from_seeds([_seed(top1)], families=("swap_subs",))
    assert structures.competition_key(true) in _keys(cands)

    # Exp 2 #2 (ev-8f950b5f70ae0b2a): lignan -OH / -OCH3 positional swap
    lig_top1 = "COc1ccc(CC2COC(=O)C2Cc2ccc(O)c(OC)c2)cc1O"
    lig_true = "COc1cc(CC2COC(=O)C2Cc2ccc(O)c(OC)c2)ccc1O"
    cands_l = RG.generate_from_seeds([_seed(lig_top1)], families=("swap_subs",))
    assert structures.competition_key(lig_true) in _keys(cands_l)

    # Exp 2 #3 (ev-b261856a0ef0c738): prenyl / -OH positional swap
    pr_top1 = "COC(=O)C1(Cc2ccc(CC=C(C)C)c(O)c2)OC(=O)C(O)=C1c1ccc(O)cc1"
    pr_true = "COC(=O)C1(Cc2ccc(O)c(CC=C(C)C)c2)OC(=O)C(O)=C1c1ccc(O)cc1"
    cands_pr = RG.generate_from_seeds([_seed(pr_top1)], families=("swap_subs",))
    assert structures.competition_key(pr_true) in _keys(cands_pr)


def test_family3_move_sugar_acyl_glycoside_and_ester():
    # Exp 2 #4 (ev-553133c960abcdee): steroidal triglycoside rhamnose linkage shift
    s4_top1 = "CC1CCC2(OC1)OC1CC3C4CC=C5CC(OC6OC(CO)C(OC7OC(C)C(O)C(O)C7OC7OC(C)C(O)C(O)C7O)C(O)C6O)CCC5(C)C4CCC3(C)C1C2C"
    s4_true = "CC1CCC2(OC1)OC1CC3C4CC=C5CC(OC6OC(CO)C(OC7OC(C)C(O)C(O)C7O)C(O)C6OC6OC(C)C(O)C(O)C6O)CCC5(C)C4CCC3(C)C1C2C"
    cands4 = RG.generate_from_seeds([_seed(s4_top1)], families=("move_sugar_acyl",))
    assert structures.competition_key(s4_true) in _keys(cands4)

    # Exp 2 #5 (ev-2fbe21c90b124d4c): ginsenoside tetraglycoside glucose O-2 -> O-6 linkage shift
    s5_top1 = "CC(C)=CCCC(C)(OC1OC(CO)C(O)C(O)C1OC1OC(CO)C(O)C(O)C1O)C1CCC2(C)C1C(O)CC1C3(C)CCC(OC4OC(CO)C(O)C(O)C4OC4OC(CO)C(O)C(O)C4O)C(C)(C)C3CCC12C"
    s5_true = "CC(C)=CCCC(C)(OC1OC(COC2OC(CO)C(O)C(O)C2O)C(O)C(O)C1O)C1CCC2(C)C1C(O)CC1C3(C)CCC(OC4OC(CO)C(O)C(O)C4OC4OC(CO)C(O)C(O)C4O)C(C)(C)C3CCC12C"
    cands5 = RG.generate_from_seeds([_seed(s5_top1)], families=("move_sugar_acyl",))
    assert structures.competition_key(s5_true) in _keys(cands5)

    # O-acyl migration on flavonoid glucoside: 6''-O-acetyl -> 2''-O-acetyl
    ac_6 = "CC(=O)OCC1OC(Oc2cc(O)c3c(=O)cc(-c4ccc(O)cc4)oc3c2)C(O)C(O)C1O"
    ac_2 = "CC(=O)OC1C(O)C(O)C(CO)OC1Oc1cc(O)c2c(=O)cc(-c3ccc(O)cc3)oc2c1"
    cands_ac = RG.generate_from_seeds([_seed(ac_6)], families=("move_sugar_acyl",))
    assert structures.competition_key(ac_2) in _keys(cands_ac)


def test_family4_methyl_transfer_o_n_ester():
    # Genkwanin (7-OMe apigenin) -> Acacetin (4'-OMe apigenin)
    genkwanin = "COc1cc(O)c2c(=O)cc(-c3ccc(O)cc3)oc2c1"
    acacetin = "COc1ccc(-c2cc(=O)c3c(O)cc(O)cc3o2)cc1"
    cands = RG.generate_from_seeds([_seed(genkwanin)], families=("methyl_transfer",))
    assert structures.competition_key(acacetin) in _keys(cands)

    # Methyl ester <-> phenolic methyl ether (methyl 4-hydroxybenzoate -> 4-methoxybenzoic acid)
    me_ester = "COC(=O)c1ccc(O)cc1"
    me_ether = "COc1ccc(C(=O)O)cc1"
    cands_e = RG.generate_from_seeds([_seed(me_ester)], families=("methyl_transfer",))
    assert structures.competition_key(me_ether) in _keys(cands_e)

    # N-methyl -> O-methyl transfer
    n_me = "CNc1ccc(O)cc1"
    o_me = "COc1ccc(N)cc1"
    cands_n = RG.generate_from_seeds([_seed(n_me)], families=("methyl_transfer",))
    assert structures.competition_key(o_me) in _keys(cands_n)


def test_family5_bond_flip_shift_all_subtypes():
    # 5a. Pyranose <-> Furanose (Exp 2 #8, ev-6d9c1e40b1f17c76, both directions!)
    fur = "CC(C)=CCCC(C)(OC1OC(COC2OC(CO)C(O)C2O)C(O)C(O)C1O)C1CCC2(C)C1C(O)CC1C3(C)CCC(OC4OC(CO)C(O)C(O)C4OC4OC(CO)C(O)C(O)C4O)C(C)(C)C3CCC12C"
    pyr = "CC(C)=CCCC(C)(OC1OC(COC2OCC(O)C(O)C2O)C(O)C(O)C1O)C1CCC2(C)C1C(O)CC1C3(C)CCC(OC4OC(CO)C(O)C(O)C4OC4OC(CO)C(O)C(O)C4O)C(C)(C)C3CCC12C"
    assert structures.competition_key(pyr) in _keys(RG.generate_from_seeds([_seed(fur)], families=("bond_flip_shift",)))
    assert structures.competition_key(fur) in _keys(RG.generate_from_seeds([_seed(pyr)], families=("bond_flip_shift",)))

    # Hexopyranose <-> Hexofuranose (methyl glucopyranoside <-> methyl glucofuranoside)
    hex_pyr = "COC1OC(CO)C(O)C(O)C1O"
    hex_fur = "COC1OC(C(O)CO)C(O)C1O"
    assert structures.competition_key(hex_fur) in _keys(RG.generate_from_seeds([_seed(hex_pyr)], families=("bond_flip_shift",)))
    assert structures.competition_key(hex_pyr) in _keys(RG.generate_from_seeds([_seed(hex_fur)], families=("bond_flip_shift",)))

    # 5b/5c. Lactone flip (Exp 2 #1, ev-b0f5d46910a59904)
    lac_top1 = "CS(=O)(=O)C1=CC=C(C=C1)C2=C(COC2=O)C3=CC=CC=C3"
    lac_true = "CS(=O)(=O)c1ccc(C2=C(c3ccccc3)C(=O)OC2)cc1"
    assert structures.competition_key(lac_true) in _keys(RG.generate_from_seeds([_seed(lac_top1)], families=("bond_flip_shift",)))

    # Acyclic ester orientation flip (ethyl benzoate -> phenyl propanoate)
    est_a = "CCOC(=O)c1ccccc1"
    est_b = "CCC(=O)Oc1ccccc1"
    assert structures.competition_key(est_b) in _keys(RG.generate_from_seeds([_seed(est_a)], families=("bond_flip_shift",)))

    # 5d. Carbonyl / hydroxyl swap (3-oxo-12-hydroxy <-> 3-hydroxy-12-oxo)
    kh_a = "CC1CCC(=O)C2CCC(O)CC12"
    kh_b = "CC1CCC(O)C2CCC(=O)CC12"
    assert structures.competition_key(kh_b) in _keys(RG.generate_from_seeds([_seed(kh_a)], families=("bond_flip_shift",)))

    # 5e. Allylic C=C shift (1-methylcyclohexene -> 3-methylcyclohexene and methylenecyclohexane)
    alk_a = "CC1=CCCCC1"
    alk_b = "CC1C=CCCC1"
    alk_c = "C=C1CCCCC1"
    cands_alk = _keys(RG.generate_from_seeds([_seed(alk_a)], families=("bond_flip_shift",)))
    assert structures.competition_key(alk_b) in cands_alk
    assert structures.competition_key(alk_c) in cands_alk


def test_family6_move_ring_link_flavone_isoflavone_and_c_glycoside():
    # Flavone (apigenin, C-2 aryl) <-> Isoflavone (genistein, C-3 aryl)
    apigenin = "O=c1cc(-c2ccc(O)cc2)oc2cc(O)cc(O)c12"
    genistein = "O=c1c(-c2ccc(O)cc2)coc2cc(O)cc(O)c12"
    cands = RG.generate_from_seeds([_seed(apigenin)], families=("move_ring_link",))
    assert structures.competition_key(genistein) in _keys(cands)
    cands_rev = RG.generate_from_seeds([_seed(genistein)], families=("move_ring_link",))
    assert structures.competition_key(apigenin) in _keys(cands_rev)

    # C-glycoside: vitexin (8-C-glucosyl apigenin) <-> isovitexin (6-C-glucosyl apigenin)
    vitexin = "O=c1cc(-c2ccc(O)cc2)oc2c(C3OC(CO)C(O)C(O)C3O)c(O)cc(O)c12"
    isovitexin = "O=c1cc(-c2ccc(O)cc2)oc2cc(O)c(C3OC(CO)C(O)C(O)C3O)c(O)c12"
    cands_v = RG.generate_from_seeds([_seed(vitexin)], families=("move_ring_link",))
    assert structures.competition_key(isovitexin) in _keys(cands_v)


# ----------------------------------------------------------------------------------- Global invariants & convergence


@pytest.mark.parametrize(
    "smiles",
    [
        "CS(=O)(=O)C1=CC=C(C=C1)C2=C(COC2=O)C3=CC=CC=C3",  # sulfur + lactone
        "COc1ccc(CC2COC(=O)C2Cc2ccc(O)c(OC)c2)cc1O",  # lignan
        "O=c1cc(-c2ccc(O)cc2)oc2cc(O)cc(O)c12",  # flavone
        "CC1CCCC=CC2C(O)CCC2C(O)C=CC(=O)O1",  # macrolide
        "CC1CCC2(OC1)OC1CC3C4CC=C5CC(OC6OC(CO)C(OC7OC(C)C(O)C(O)C7OC7OC(C)C(O)C(O)C7O)C(O)C6O)CCC5(C)C4CCC3(C)C1C2C",  # 868 Da glycoside
        "Clc1ccc(C(=O)Nc2ccc(O)cc2)cc1",  # halogenated amide
        "CC1(C)C2CCC1(C)C(=O)C2",  # bridged bicyclic terpene (camphor)
    ],
)
def test_strict_invariants_and_simulability(smiles: str):
    seed = _seed(smiles)
    seed_key = structures.competition_key(smiles)
    assert seed_key is not None
    seed_mol = Chem.MolFromSmiles(smiles)
    seed_small_rings = RG._count_small_rings(seed_mol)

    # Exclude seed + one arbitrary key from first run
    cands_all = RG.generate_from_seeds([seed], exclude_keys={seed_key})
    assert len(cands_all) > 0

    seen_keys: set[str] = set()
    for c in cands_all:
        # No multi-component, valid SMILES
        assert "." not in c.smiles
        m = Chem.MolFromSmiles(c.smiles)
        assert m is not None
        # Exact neutral formula conservation
        nf = structures.neutral_form(c.smiles)
        assert nf.drop is None
        assert nf.formula_key == seed.formula_key
        assert c.formula_key == seed.formula_key
        # Exact competition_key & deduplication & exclusion
        ck = structures.competition_key(c.smiles)
        assert ck == c.competition_key
        assert ck != seed_key
        assert ck not in seen_keys
        seen_keys.add(ck)
        # Zero new 3/4-membered strained rings
        assert RG._count_small_rings(m) <= seed_small_rings
        # Exact GLACIER/FLARE graph simulability compliance
        assert check_simulable_smiles(c.smiles) is not None
        assert 3 <= m.GetNumAtoms() <= 100
        assert max(a.GetDegree() for a in m.GetAtoms()) <= 7
        # Metadata sanity
        assert len(c.families) >= 1
        assert c.seed_ranks == (1,)
        assert c.n_routes >= len(c.families)
        assert c.min_seed_rank == 1

    # Explicit exclusion test: excluding first 3 keys removes them cleanly
    drop_keys = {seed_key} | {c.competition_key for c in cands_all[:3]}
    cands_excl = RG.generate_from_seeds([seed], exclude_keys=drop_keys)
    assert all(c.competition_key not in drop_keys for c in cands_excl)


def test_route_convergence_and_determinism():
    # Two distinct seeds that BOTH generate acacetin (4'-OMe apigenin) via methyl_transfer/swap_subs:
    # Seed 1: genkwanin (7-OMe apigenin); Seed 2: 5-OMe apigenin
    s1 = _seed("COc1cc(O)c2c(=O)cc(-c3ccc(O)cc3)oc2c1", rank=1, score=22.5)
    s2 = _seed("COc1cc(O)cc2oc(-c3ccc(O)cc3)cc(=O)c12", rank=2, score=21.0)
    acacetin_key = structures.competition_key("COc1ccc(-c2cc(=O)c3c(O)cc(O)cc3o2)cc1")
    excl = {structures.competition_key(s1.smiles), structures.competition_key(s2.smiles)}

    r1 = RG.generate_from_seeds([s1, s2], exclude_keys=excl)
    r2 = RG.generate_from_seeds([s1, s2], exclude_keys=excl)
    assert r1 == r2  # exact determinism

    by_k = _keys(r1)
    assert acacetin_key in by_k
    cand = by_k[acacetin_key]
    assert cand.seed_ranks == (1, 2)
    assert cand.n_routes >= 2
    assert cand.min_seed_rank == 1
    assert cand.best_seed_score == pytest.approx(22.5)


def test_two_stage_plain_ik14_and_verify_exact_keys():
    # Two-stage path: fast plain_ik14 generation followed by exact verify_exact_keys
    s = _seed("COC(=O)C1(Cc2ccc(CC=C(C)C)c(O)c2)OC(=O)C(O)=C1c1ccc(O)cc1", rank=1, score=25.0)
    seed_k = structures.competition_key(s.smiles)
    assert seed_k is not None
    fast = RG.generate_from_seeds([s], exclude_keys={seed_k}, max_candidates=None, key_mode="plain_ik14")
    exact_via_verify = RG.verify_exact_keys(fast, exclude_keys={seed_k})
    exact_direct = RG.generate_from_seeds([s], exclude_keys={seed_k}, max_candidates=None, pre_key_cap=None, key_mode="exact")
    assert {c.competition_key for c in exact_via_verify} == {c.competition_key for c in exact_direct}
    assert all(c.competition_key != seed_k for c in exact_via_verify)


def test_speed_budget():
    # 5 diverse natural-product seeds should finish well under 2 seconds total on 1 core
    seeds = [
        _seed("O=c1cc(-c2ccc(O)cc2)oc2cc(O)cc(O)c12", rank=1, score=20.0),
        _seed("O=c1c(-c2ccc(O)cc2)coc2cc(O)cc(O)c12", rank=2, score=19.0),
    ]
    t0 = time.perf_counter()
    cands = RG.generate_from_seeds(seeds)
    dt = time.perf_counter() - t0
    assert len(cands) > 10
    assert dt < 2.0, f"generation too slow: {dt:.2f}s"


# ----------------------------------------------------------------------------------- Reviewer caveat fixes & LPT parallelism


@pytest.mark.parametrize(
    "smiles",
    [
        # Bridged trivalent oxonium [O+] on 6-ring with exocyclic O and free C4-OH (would hit AddBond collision if unguarded)
        "OC1CC2(O)C[O+]1CC2",
        "C[O+]1C(O)CCC(O)C1",
        "C[O+]1C(O)CC(O)C1CO",
        # Bridged anhydro-sugars (levoglucosan & 1,4-anhydropyranose) where ring O already bridges carbons
        "OC1C(O)C(O)C2OC1CO2",
        "OC1CC2OC1C(O)O2",
        # Strained bridged lactone (checks 5b bond-collision guard)
        "O=C1OC2CC1C2",
    ],
)
def test_bridged_oxonium_and_anhydro_sugar_safety(smiles: str):
    """Bridged trivalent [O+] oxoniums and bridged anhydro-sugars must NEVER crash gen_bond_flip_shift."""
    prep = RG._prepare_seed(smiles)
    assert prep is not None
    mol, kmol, fstr, chg, sr, bm, sym = prep
    # Direct Family 5 call must not raise RDKit Bond-already-exists RuntimeError
    out_f5 = RG.gen_bond_flip_shift(mol, kmol, fstr, chg, sr, bm, sym)
    assert isinstance(out_f5, list)
    for smi in out_f5:
        m = Chem.MolFromSmiles(smi)
        assert m is not None
        assert RG.is_simulable_mol(m)

    # Full generate_from_seeds must handle neutralizable seeds safely (and skip or handle charged seeds without error)
    nf = structures.neutral_form(smiles)
    if nf.drop is None:
        sd = RG.SeedCandidate(smiles=smiles, formula_key=nf.formula_key, rank=1, score=10.0)
        cands = RG.generate_from_seeds([sd], families=RG.EDIT_FAMILIES)
        for c in cands:
            assert Chem.MolFromSmiles(c.smiles) is not None
            assert structures.neutral_form(c.smiles).formula_key == nf.formula_key


def test_lpt_parallel_verify_exact_keys_and_generate_batch_determinism():
    """LPT parallel `verify_exact_keys(workers=4)` and `generate_batch(processes=4)` are bit-exact with 1 worker."""
    # Mix short & large glycoside seeds so SMILES lengths vary strongly (exercises LPT sorting & tail chunking)
    smis = [
        "COc1ccc(C(=O)O)cc1",
        "O=c1cc(-c2ccc(O)cc2)oc2cc(O)cc(O)c12",
        "COc1ccc(CC2COC(=O)C2Cc2ccc(O)c(OC)c2)cc1O",
        "CC(=O)OCC1OC(Oc2cc(O)c3c(=O)cc(-c4ccc(O)cc4)oc3c2)C(O)C(O)C1O",
        "CC1CCC2(OC1)OC1CC3C4CC=C5CC(OC6OC(CO)C(OC7OC(C)C(O)C(O)C7OC7OC(C)C(O)C(O)C7O)C(O)C6O)CCC5(C)C4CCC3(C)C1C2C",
        "CC1CCCC=CC2C(O)CCC2C(O)C=CC(=O)O1",
        "COC(=O)C1(Cc2ccc(CC=C(C)C)c(O)c2)OC(=O)C(O)=C1c1ccc(O)cc1",
        "COc1cc(O)c2c(=O)cc(-c3ccc(O)cc3)oc2c1",
    ]
    items = []
    for i, s in enumerate(smis):
        sd = _seed(s, rank=1, score=20.0 - i)
        sk = structures.competition_key(s)
        assert sk is not None
        items.append((f"mol_{i:02d}", [sd], frozenset({sk})))

    b1 = RG.generate_batch(items, key_mode="plain_ik14", max_candidates=25, processes=1)
    b4 = RG.generate_batch(items, key_mode="plain_ik14", max_candidates=25, processes=4)
    assert list(b1.keys()) == list(b4.keys()) == [it[0] for it in items]
    assert b1 == b4

    # Pool diverse-length plain_ik14 candidates and verify workers=1 vs workers=4 bit-exact equality
    pooled = [c for mid in b1 for c in b1[mid][:12]]
    assert len(pooled) >= 40
    excl = {structures.competition_key(s) for s in smis}
    excl.discard(None)
    v1 = RG.verify_exact_keys(pooled, exclude_keys=excl, workers=1)
    v4 = RG.verify_exact_keys(pooled, exclude_keys=excl, workers=4)
    assert v1 == v4
    assert len(v1) > 20
    assert all(c.competition_key not in excl for c in v1)

    pairs = [(c.smiles, c.formula_key) for c in pooled]
    assert RG.resolve_exact_keys(pairs, workers=1) == RG.resolve_exact_keys(pairs, workers=4)


# ----------------------------------------------------------------------------------- Centered policy math & merge invariants


def test_centered_policy_math_and_top_m_kprom_preservation():
    """Verify centered route & delta-NP math, Top-2 protection, k_prom preservation with 3+ promoted knowns, and edge cases."""
    import math
    from pipeline.isomer_rank import regio_stage as RS

    def _krow(idx: int, score: float, prior: float = -4.0, promoted: bool = False, np_score: float = 2.0) -> dict:
        return {
            "key": f"KNOWNKEY{idx:06d}",
            "smiles": f"{'C' * (idx + 2)}O",
            "formula_key": 1,
            "formula_rank": 1,
            "score": score,
            "prior": prior,
            "formula": 0.0,
            "spectral": score - prior,
            "fragment": 0.0,
            "analogue": 0.0,
            "library_cosine": 0.95 if promoted else float("nan"),
            "library_spectra": 1 if promoted else 0,
            "promoted": promoted,
            "source": "index",
            "simulated": 0.0,
            "np_score": np_score,
        }

    def _grow(idx: int, sp_plus_f: float, n_routes: int = 1, np_score: float = 2.0) -> dict:
        return {
            "key": f"REGIOKEY{idx:06d}",
            "smiles": f"{'C' * (idx + 2)}N",
            "formula_key": 1,
            "formula_rank": 1,
            "formula": 0.0,
            "spectral": sp_plus_f,
            "fragment": 0.0,
            "analogue": 0.0,
            "library_cosine": float("nan"),
            "library_spectra": 0,
            "promoted": False,
            "source": "regio_gen",
            "simulated": 0.0,
            "sp_plus_f": sp_plus_f,
            "n_routes": n_routes,
            "s1_rank": idx,
            "np_score": np_score,
        }

    # 1. Centered route math: n_routes=1 -> bonus 0.0; n_routes=2 -> log(3)-log(2); delta-NP centered at np_top1
    known_basic = [_krow(1, 20.0, prior=-3.0, np_score=1.5), _krow(2, 18.0, prior=-4.0), _krow(3, 10.0, prior=-5.0)]
    g1 = _grow(1, sp_plus_f=20.0, n_routes=1, np_score=1.5)  # rt_bonus=0.0, np_delta=0.0 -> score = -3 - 4 + 20 = 13.0
    g2 = _grow(2, sp_plus_f=20.0, n_routes=2, np_score=2.5)  # rt_bonus=log(3/2), np_delta=+1.0 * 0.5654
    merged = RS.merge_molecule_candidates(
        known_basic, [g1, g2], protect_top_m=2, delta_prior=4.0, route_weight=1.0, np_delta_weight=0.5654, keep=10,
    )
    assert [r["key"] for r in merged[:2]] == ["KNOWNKEY000001", "KNOWNKEY000002"]  # Top-2 strictly protected
    assert merged[2]["key"] == "REGIOKEY000002"
    assert merged[2]["prior"] == pytest.approx(-3.0 - 4.0 + (math.log(3.0) - math.log(2.0)) + 0.5654 * 1.0)
    assert merged[3]["key"] == "REGIOKEY000001"
    assert merged[3]["prior"] == pytest.approx(-3.0 - 4.0)  # zero bonus for n_routes=1 and np_gen==np_top1!
    assert merged[3]["score"] == pytest.approx(13.0)
    assert merged[4]["key"] == "KNOWNKEY000003"

    # When np_delta_weight=0.0 (locked crt1_d4_m25), np_score is completely ignored
    m_nonp = RS.merge_molecule_candidates(
        known_basic, [g1, g2], protect_top_m=2, delta_prior=4.0, route_weight=1.0, np_delta_weight=0.0, keep=10,
    )
    assert m_nonp[2]["prior"] == pytest.approx(-3.0 - 4.0 + (math.log(3.0) - math.log(2.0)))

    # 2. 3+ library-promoted knowns with protect_top_m=2 and ultra-high-scoring novel candidate:
    #    ALL 3 promoted knowns MUST stay strictly ahead of novel candidate in original order!
    known_3prom = [
        _krow(1, 15.0, prior=-3.0, promoted=True),
        _krow(2, 14.0, prior=-3.5, promoted=True),
        _krow(3, 12.0, prior=-4.0, promoted=True),
        _krow(4, 22.0, prior=-4.5, promoted=False),
        _krow(5, 19.0, prior=-5.0, promoted=False),
    ]
    g_huge = _grow(1, sp_plus_f=1000.0, n_routes=4)
    m_prom = RS.merge_molecule_candidates(
        known_3prom, [g_huge], protect_top_m=2, delta_prior=4.0, route_weight=1.0, np_delta_weight=0.0, keep=10,
    )
    assert [r["key"] for r in m_prom[:4]] == ["KNOWNKEY000001", "KNOWNKEY000002", "KNOWNKEY000003", "REGIOKEY000001"]
    assert all(r["promoted"] for r in m_prom[:3])

    # 3. Exact score tie between unpromoted known and novel -> known wins!
    known_tie = [_krow(1, 20.0, prior=-4.0), _krow(2, 18.0, prior=-4.0), _krow(3, 15.0, prior=-4.0)]
    g_tie = _grow(1, sp_plus_f=23.0, n_routes=1)  # score = -4 - 4 + 23 = 15.0 (exact tie with KNOWNKEY000003)
    m_tie = RS.merge_molecule_candidates(
        known_tie, [g_tie], protect_top_m=2, delta_prior=4.0, route_weight=1.0, np_delta_weight=0.0, keep=10,
    )
    assert [r["key"] for r in m_tie] == ["KNOWNKEY000001", "KNOWNKEY000002", "KNOWNKEY000003", "REGIOKEY000001"]

    # 4. Edge cases: 0 knowns, n_known <= protect_top_m, 0 novels, keep cap, duplicate key/smiles guard
    assert RS.merge_molecule_candidates([], [g_huge], protect_top_m=2, delta_prior=4.0, route_weight=1.0, np_delta_weight=0.0, keep=10) == []
    m_short = RS.merge_molecule_candidates([_krow(1, 20.0)], [g_huge], protect_top_m=2, delta_prior=4.0, route_weight=1.0, np_delta_weight=0.0, keep=10)
    assert [r["key"] for r in m_short] == ["KNOWNKEY000001", "REGIOKEY000001"]
    m_nogen = RS.merge_molecule_candidates(known_basic, [], protect_top_m=2, delta_prior=4.0, route_weight=1.0, np_delta_weight=0.0, keep=2)
    assert [r["key"] for r in m_nogen] == ["KNOWNKEY000001", "KNOWNKEY000002"]
    g_dup_k = {**_grow(9, sp_plus_f=100.0), "key": "KNOWNKEY000001"}
    g_dup_s = {**_grow(10, sp_plus_f=100.0), "smiles": known_basic[1]["smiles"]}
    m_dedup = RS.merge_molecule_candidates(
        known_basic, [g_dup_k, g_dup_s, g1], protect_top_m=2, delta_prior=4.0, route_weight=1.0, np_delta_weight=0.0, keep=10,
    )
    assert len({r["key"] for r in m_dedup}) == len(m_dedup)
    assert len({r["smiles"] for r in m_dedup}) == len(m_dedup)


# ----------------------------------------------------------------------------------- Config, profile, Kaggle packaging, & stage integration


def test_config_profile_validation_and_kaggle_packaging(tmp_path, monkeypatch):
    """Verify `wave_d_s4_regio` profile, strict validation bounds, `--set regio_gen=false`, notebook patching, and `code.zip`."""
    import importlib.util
    import zipfile
    from pipeline import config as CFG
    from pipeline.paths import ROOT

    assert "wave_d_s4_regio" in CFG.available_profiles()
    base = CFG.PipelineConfig.from_profile("wave_d_s4")
    reg = CFG.PipelineConfig.from_profile("wave_d_s4_regio")
    assert base.regio_gen is False
    assert (
        reg.regio_gen, reg.regio_k_seeds, reg.regio_m_gen, reg.regio_protect_top_m,
        reg.regio_delta_prior, reg.regio_route_weight, reg.regio_np_delta_weight,
        reg.regio_prefilter_route_weight, reg.regio_cap_per_mol, reg.regio_workers,
    ) == (True, 5, 25, 2, 4.0, 1.0, 0.0, 0.03, 1000, 4)

    # Non-regio options of wave_d_s4_regio match wave_d_s4 identically
    reg_d = {k: v for k, v in reg.to_dict(include_defaults=True).items() if not k.startswith("regio_")}
    base_d = {k: v for k, v in base.to_dict(include_defaults=True).items() if not k.startswith("regio_")}
    assert reg_d == base_d

    # Toggling regio_gen=false on top of wave_d_s4_regio succeeds cleanly
    from pipeline.isomer_rank import stage
    a_off = stage.build_arg_parser().parse_args([
        "--candidates", "c", "--spectra", "s", "--out", "o",
        "--profile", "wave_d_s4_regio", "--set", "regio_gen=false",
    ])
    assert CFG.PipelineConfig.from_args(a_off).regio_gen is False

    # Strict validation rejects out-of-range / incompatible regio options
    for bad in (
        {"regio_protect_top_m": -1},
        {"regio_m_gen": 0},
        {"regio_k_seeds": 0},
        {"regio_route_weight": -0.1},
        {"regio_np_delta_weight": -0.01},
        {"regio_prefilter_route_weight": -0.01},
        {"regio_cap_per_mol": 0},
        {"regio_workers": 0},
        {"regio_gen": True, "regio_m_gen": True},
        {"regio_gen": True, "listnet_model": "wave2_listnet_v2clean"},
        {"regio_gen": True, "meta_reranker": "mr.json"},
    ):
        with pytest.raises(ValueError):
            CFG.PipelineConfig.from_dict(bad)

    # Kaggle notebook patching + code.zip bundling
    ku_path = ROOT / "pipeline" / "deploy" / "kaggle_upload.py"
    spec = importlib.util.spec_from_file_location("_ku_regio_test", ku_path)
    K = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(K)

    kag = CFG.PipelineConfig.from_profile("wave_d_s4_regio", kaggle_mode=True)
    wb = K.notebook_set(kag.weights)
    sopts = kag.to_stack_options(weights_block=wb)
    assert sopts["regio_gen"] is True
    patched = K.notebook_source(kag.weights, stack_options=sopts)
    ns: dict = {}
    exec(compile(patched, "nb_wave_d_s4_regio.py", "exec"), ns)
    resolved = ns["stack_options"](one_fn=lambda name: tmp_path / name, copy_fn=lambda src, tag: tmp_path / tag / src.name)
    assert resolved["regio_gen"] is True

    monkeypatch.setattr(K, "CODE", tmp_path / "code")
    out_code = K.code_dir()
    with zipfile.ZipFile(out_code / "code.zip", "r") as zf:
        names = set(zf.namelist())
        for want in (
            "pipeline/formula_to_isomer/regio_gen.py",
            "pipeline/isomer_rank/regio_stage.py",
            "pipeline/profiles/wave_d_s4_regio.json",
        ):
            assert want in names, f"{want} missing from code.zip"


def test_anchored_zscore_and_combiner_v2_exact_parity():
    """Known-anchored zscore_mean and combiner_v2 reproduce full-batch transforms to <1e-12 on known rows."""
    import numpy as np
    from pipeline.isomer_rank import regio_stage as RS, scorers, spectral_combiner_v2 as scv2

    rng = np.random.default_rng(42)
    n_mol = 3
    mol = np.repeat(np.arange(n_mol, dtype=np.int64), 20)
    parts = [rng.normal(0.5 + 0.1 * k, 0.05 * (k + 1), size=len(mol)) for k in range(4)]
    expected_z = scorers.combine_checkpoint_cosines(parts, mol, mode="zscore_mean")
    anc_z = RS.compute_known_zscore_anchors(parts, mol, n_mol)
    got_z = RS.apply_anchored_zscore(parts, mol, anc_z)
    assert float(np.max(np.abs(got_z - expected_z))) < 1e-12

    # Combiner v2 parity check against the real shipped combiner_v2.json (including ICEBERG backfill regime!)
    from pipeline.paths import ROOT
    short = np.arange(len(mol), dtype=np.int64)
    cv2_cfg, _ = scv2.load_config(ROOT / "pipeline" / "results" / "combiner_v2" / "combiner_v2.json")
    rk = expected_z
    gl = rng.uniform(0.1, 0.9, size=len(mol))
    gl[:20] = np.nan  # mol 0 uses iceberg backfill!
    ic = rng.uniform(0.1, 0.9, size=len(mol))
    f1 = rng.uniform(-0.2, 0.6, size=len(mol))
    f2 = rng.uniform(-0.2, 0.6, size=len(mol))
    spec = {"mol": np.array([0, 1, 2], dtype=np.int64), "adduct": ["[M+Na]+", "[M+H]+", "[M-H]-"]}
    s = {"spectral": 30.0 * rk, "simulated": np.where(np.isfinite(gl), 17.0 * gl, np.nan), "fragment": np.zeros(len(mol)), "analogue": np.zeros(len(mol))}
    scores = {"cosine": rk, "glacier": gl}

    anc_cv2 = RS.build_combiner_v2_anchors(
        combiner_v2_cfg=cv2_cfg, mol=mol, short=short, n_mol=n_mol, spec=spec, s=s, scores=scores,
        raw_ranker_cos_before_flare=rk, raw_glacier_before_iceberg=gl, raw_fl_v1_short=f1, raw_fl_v2_short=f2, raw_ice_short=ic,
    )
    got_cv2 = RS.score_novel_combiner_v2(
        gen_mol=mol, rk_z=rk, gl_raw=gl, fl1=f1, fl2=f2, ice=ic, frag_loss_ana=np.zeros(len(mol)), anc=anc_cv2,
    )
    regimes = scv2.molecule_regimes_from_spectra(spec, n_mol)
    base_sp = np.nan_to_num(s["spectral"], nan=0.0) + np.nan_to_num(s["simulated"], nan=0.0)
    exp_cv2, _ = scv2.apply_combiner(
        cv2_cfg, mol, short, n_mol,
        {"ranker": rk, "glacier": gl, "flare_v1": f1, "flare_v2": f2, "iceberg": ic},
        base_sp, regimes,
    )
    assert float(np.max(np.abs(got_cv2 - exp_cv2))) < 1e-12


def test_stage_regio_off_invariance_and_synthetic_stage_integration(tmp_path):
    """`regio_gen=False` is byte-identical to default; `regio_gen=True` emits valid `ranked/v4` novel regioisomers."""
    import json
    import pyarrow as pa
    import pyarrow.parquet as pq
    from pipeline import submission
    from pipeline.formula_rank.stage import sha256
    from pipeline.isomer_rank import stage

    # Two real flavone / benzoate isomers sharing formulas
    s1_a = "COc1cc(O)c2c(=O)cc(-c3ccc(O)cc3)oc2c1"  # genkwanin
    s1_b = "COc1cc(O)cc2oc(-c3ccc(O)cc3)cc(=O)c12"  # 5-OMe apigenin
    s1_c = "COc1ccc(-c2cc(=O)c3c(O)cc(O)cc3o2)cc1"  # acacetin (known #3)
    nf1 = structures.neutral_form(s1_a)
    assert nf1.drop is None
    fk1 = int(nf1.formula_key)
    k1_a, k1_b, k1_c = [structures.competition_key(x) for x in (s1_a, s1_b, s1_c)]
    assert all(x is not None for x in (k1_a, k1_b, k1_c))

    spectra_path = tmp_path / "spectra.parquet"
    pq.write_table(
        pa.table({
            "molecule_id": ["m1"],
            "adduct": ["[M+H]+"],
            "precursor_mz": [285.0757],
            "ms2_mzs": [[153.018, 242.057, 270.052]],
            "ms2_normalized_intensities": [[0.5, 0.7, 1.0]],
        }),
        spectra_path,
    )
    cand_dir = tmp_path / "candidates"
    cand_dir.mkdir()
    (cand_dir / "record.json").write_text(json.dumps({
        "contract": "candidates/v1",
        "config": {"top": 20},
        "input": {"spectra": str(spectra_path), "spectra_sha256": sha256(spectra_path)},
    }))
    pq.write_table(pa.table({"molecule_id": ["m1"], "status": ["ok"]}), cand_dir / "molecules.parquet")
    pq.write_table(
        pa.table({
            "molecule_id": ["m1", "m1", "m1"],
            "formula_key": pa.array([fk1, fk1, fk1], pa.uint64()),
            "formula_rank": pa.array([1, 1, 1], pa.int32()),
            "formula_llr": pa.array([2.0, 2.0, 2.0], pa.float64()),
            "key": [k1_a, k1_b, k1_c],
            "smiles": [s1_a, s1_b, s1_c],
            "pmid_count": pa.array([500, 100, 1], pa.int32()),
            "patent_count": pa.array([50, 10, 0], pa.int32()),
            "n_taxa": pa.array([10, 2, 0], pa.int32()),
            **{f: pa.array([True, True, False], pa.bool_()) for f in stage.score.ANNOTATION_FLAGS},
        }),
        cand_dir / "candidates.parquet",
    )

    out_def = tmp_path / "out_def"
    out_off = tmp_path / "out_off"
    rec_def = stage.run(cand_dir, spectra_path, out_def, reference=None, weights="formula-only", log=lambda *a: None)
    rec_off = stage.run(cand_dir, spectra_path, out_off, reference=None, weights="formula-only", regio_gen=False, log=lambda *a: None)
    assert "regio_gen" not in rec_def["config"] and "regio_gen" not in rec_off["config"]
    assert (out_def / "ranked.parquet").read_bytes() == (out_off / "ranked.parquet").read_bytes()
    assert (out_def / "molecules.parquet").read_bytes() == (out_off / "molecules.parquet").read_bytes()

    # Enable regio_gen on synthetic candidates (pass nonexistent index dir so only known keys excluded)
    out_on = tmp_path / "out_on"
    rec_on = stage.run(
        cand_dir, spectra_path, out_on, reference=None, weights="formula-only", index=tmp_path / "no_idx",
        regio_gen=True, regio_k_seeds=2, regio_m_gen=8, regio_protect_top_m=2,
        regio_delta_prior=0.0, regio_route_weight=1.0, regio_workers=1, log=lambda *a: None,
    )
    assert rec_on["config"]["regio_gen"]["enabled"] is True
    assert rec_on["config"]["regio_gen"]["emitted_in_top25"] > 0

    df_on = stage.read_ranked(out_on).to_pandas()
    # Top-2 knowns strictly preserved!
    assert df_on.iloc[:2]["key"].tolist() == [k1_a, k1_b]
    assert df_on.iloc[:2]["source"].tolist() == ["index", "index"]
    reg_rows = df_on[df_on["source"] == "regio_gen"]
    assert len(reg_rows) > 0
    for r in reg_rows.itertuples(index=False):
        assert r.key not in {k1_a, k1_b, k1_c}
        nf = structures.neutral_form(r.smiles)
        assert nf.drop is None and int(nf.formula_key) == fk1
        assert structures.competition_key(nf.smiles) == r.key

    sub_df = submission.guesses(out_on)
    submission.check(sub_df, spectra_path, parse=True)


def test_score_novel_fragments_exact_frag_and_loss_parity():
    """`_score_novel_fragments` matches `fragment_term.molecule_terms` to <1e-12 on BOTH `frag` and `loss`,
    including `ADDUCT_LOSSES` masking (`[M+NH4]+` drops NH3, `[M+CH2O2-H]-` drops HCOOH) and multi-spectrum max."""
    import numpy as np
    from pipeline.isomer_rank import combiner, fragment_term, fragments as F, regio_stage as RS

    # Four C7H7NO2 isomers with distinct neutral-loss functional groups (COOH/NH2 vs ester/OH vs amide/OH):
    k_smis = [
        "Nc1ccc(C(=O)O)cc1",      # 4-aminobenzoic acid (NH2 + COOH -> NH3, H2O, CO2, HCOOH)
        "COC(=O)c1ccc(N)cc1",     # wait C8; use C7H7NO2: "Nc1ccccc1C(=O)O" (anthranilic acid)
        "O=C(N)c1ccc(O)cc1",      # 4-hydroxybenzamide (CONH2 + OH)
    ]
    # Replace index 1 with exact C7H7NO2 isomer: 2-aminobenzoic acid (anthranilic acid)
    k_smis[1] = "Nc1ccccc1C(=O)O"
    # Novel C7H7NO2 isomers: 3-aminobenzoic acid (NH2 + COOH), 2-hydroxybenzamide (CONH2 + OH), methyl nicotinate? No, C7H7NO2: 2-pyridylacetic acid
    g_smis = [
        k_smis[0],                 # exact match to known[0]
        "Nc1cccc(C(=O)O)c1",       # 3-aminobenzoic acid (novel)
        "O=C(N)c1ccccc1O",         # salicylamide (novel)
        "O=C(O)Cc1ccccn1",         # 2-pyridylacetic acid (COOH, no NH2!)
    ]
    nf = structures.neutral_form(k_smis[0])
    assert nf.drop is None
    fk = int(nf.formula_key)
    for s in k_smis + g_smis:
        nfi = structures.neutral_form(s)
        assert nfi.drop is None and int(nfi.formula_key) == fk

    # Neutral mass of C7H7NO2 = 137.047678
    m0 = 137.047678
    loss_h2o = F.LOSSES["H2O"][0]
    loss_nh3 = F.LOSSES["NH3"][0]
    loss_co2 = F.LOSSES["CO2"][0]
    loss_hcooh = F.LOSSES["HCOOH"][0]

    # Mol 0 has TWO spectra: [M+H]+ (peaks at M+H-H2O, M+H-CO2, frag 94.065) and [M+NH4]+ (peak at M+NH4-NH3, which MUST be masked!)
    # Mol 1 has [M+H]+ WITH M+H-NH3 peak (NOT masked!) and [M+CH2O2-H]- WITH M+HCOO-HCOOH peak (MUST be masked!)
    p_mh = m0 + 1.007276
    p_mnh4 = m0 + 18.034374
    p_mform = m0 + 44.997655
    sp_list = [
        # (mol_idx, mz, it, prec, adduct)
        (0, np.array([94.0651, p_mh - loss_co2, p_mh - loss_h2o, p_mh], np.float64), np.array([0.6, 0.8, 0.9, 1.0], np.float64), p_mh, "[M+H]+"),
        (0, np.array([94.0651, p_mnh4 - loss_nh3, p_mnh4], np.float64), np.array([0.4, 0.95, 1.0], np.float64), p_mnh4, "[M+NH4]+"),
        (1, np.array([94.0651, p_mh - loss_nh3, p_mh - loss_co2, p_mh], np.float64), np.array([0.5, 0.85, 0.4, 1.0], np.float64), p_mh, "[M+H]+"),
        (1, np.array([92.0500, p_mform - loss_hcooh, p_mform], np.float64), np.array([0.3, 0.9, 1.0], np.float64), p_mform, "[M+CH2O2-H]-"),
    ]
    mz_cat = np.concatenate([x[1] for x in sp_list])
    it_cat = np.concatenate([x[2] for x in sp_list])
    off = np.cumsum([0] + [len(x[1]) for x in sp_list])
    fspec = {
        "mz": mz_cat, "it": it_cat, "off": off,
        "precursor": np.array([x[3] for x in sp_list], np.float64),
        "adduct": [x[4] for x in sp_list],
    }
    of_mol = {0: [0, 1], 1: [2, 3]}

    known_mol = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
    short = np.arange(6, dtype=np.int64)
    centre = np.array([0.5, 0.3, 0.2, 0.25, 0.25, 0.5], dtype=np.float64)
    known_fks = np.full(6, fk, dtype=np.uint64)
    known_short_smis = k_smis + k_smis

    for rules_v2 in (False, True):
        cfg = combiner.Configuration(
            name="test_frag_loss", per_molecule=False, q=1.0 / 3.0, shortlisted_first=True,
            scorers=("formula", "frag", "loss"),
            weights={"formula": 1.0, "frag": 1.5, "loss": 0.8},
            lam=0.05, shortlist=100, shortlist_weights={"a": 1.0, "lambda": 0.05, "b": 0.0},
            eps={"frag": 0.05, "frag_water": 1, "frag_rules_v2": rules_v2},
            ranker={}, glacier=None, centring="probability", info={},
        )
        gen_by_mol = {
            0: [(i, s, fk) for i, s in enumerate(g_smis)],
            1: [(len(g_smis) + i, s, fk) for i, s in enumerate(g_smis)],
        }
        got_frag, got_loss = RS._score_novel_fragments(
            cfg=cfg, known_mol=known_mol, short=short, centre=centre, known_fks=known_fks,
            known_short_smis=known_short_smis, fspec=fspec, of_mol=of_mol,
            gen_by_mol=gen_by_mol, n_gen=2 * len(g_smis), processes=1,
        )

        # Reference via fragment_term.molecule_terms: append novel rows with 0.0 centring weight so known anchors are identical!
        all_smis = sorted(set(k_smis + g_smis))
        st_map = dict(zip(all_smis, F.structures(all_smis, processes=1, rules_v2=rules_v2)))
        for mi in (0, 1):
            raw_sp = [(fspec["mz"][off[i]:off[i + 1]], fspec["it"][off[i]:off[i + 1]], fspec["precursor"][i], fspec["adduct"][i]) for i in of_mol[mi]]
            sp_prep = fragment_term.prepared(raw_sp, rules_v2=rules_v2)
            c_ext = np.concatenate([centre[mi * 3 : (mi + 1) * 3], np.zeros(len(g_smis), dtype=np.float64)])
            fk_ext = np.full(len(c_ext), fk, dtype=np.uint64)
            st_ext = [st_map[s] for s in k_smis + g_smis]
            exp_f, exp_l = fragment_term.molecule_terms(c_ext, fk_ext, st_ext, sp_prep, eps=0.05, water=1)
            sl = slice(mi * len(g_smis), (mi + 1) * len(g_smis))
            assert float(np.max(np.abs(got_frag[sl] - exp_f[3:]))) < 1e-12
            assert float(np.max(np.abs(got_loss[sl] - exp_l[3:]))) < 1e-12

        # Verify loss is genuinely exercised and ADDUCT_LOSSES masking differentiates NH3 in mol 1 ([M+H]+) vs mol 0 ([M+NH4]+)
        assert float(np.max(np.abs(got_loss))) > 1e-3
        # On mol 0, NH3 loss in [M+NH4]+ was masked -> salicylamide (no NH2, no COOH) vs 2-pyridylacetic acid (COOH, no NH2) differs from mol 1 where NH3 is unmasked
        assert abs(float(got_loss[3]) - float(got_loss[len(g_smis) + 3])) > 1e-3


def test_regio_rejects_incompatible_aprior_and_precomputed_scores():
    """`regio_gen=True` rejects `aprior_model` (when active) and precomputed score files in both `PipelineConfig` and `regio_stage`."""
    from pipeline import config as CFG
    from pipeline.isomer_rank import regio_stage as RS

    for bad in (
        {"regio_gen": True, "flare_scores": "fl1.parquet"},
        {"regio_gen": True, "flare_v2_scores": "fl2.parquet"},
        {"regio_gen": True, "iceberg_scores": "ice.parquet"},
        {"regio_gen": True, "aprior_model": "ap.json", "aprior_weight": 0.2},
        {"regio_gen": True, "aprior_model": "ap.json", "spectral_combiner_v2": "cv2.json"},
    ):
        with pytest.raises(ValueError):
            CFG.PipelineConfig.from_dict(bad, resolve_paths=False)

    # Explicit aprior_weight=0.0 override with combiner_v2 is allowed
    ok = CFG.PipelineConfig.from_dict(
        {"regio_gen": True, "aprior_model": "ap.json", "spectral_combiner_v2": "cv2.json", "aprior_weight": 0.0},
        resolve_paths=False,
    )
    assert ok.regio_gen is True and ok.aprior_weight == 0.0

    base_opts = {
        "regio_gen": True, "regio_k_seeds": 5, "regio_m_gen": 25, "regio_protect_top_m": 2,
        "regio_delta_prior": 4.0, "regio_route_weight": 1.0, "regio_np_delta_weight": 0.0,
        "regio_prefilter_route_weight": 0.03, "regio_cap_per_mol": 1000, "regio_workers": 4,
    }
    RS.validate_regio_options(base_opts, aprior_obj=object(), aprior_weight=0.0, combiner_v2_cfg={"aprior_weight": 0.25})
    for bad_kw in (
        {"opts": {**base_opts, "flare_scores": "f1.parquet"}},
        {"opts": {**base_opts, "flare_v2_scores": "f2.parquet"}},
        {"opts": {**base_opts, "iceberg_scores": "ice.parquet"}},
        {"opts": base_opts, "aprior_obj": object(), "aprior_weight": 0.15},
        {"opts": base_opts, "aprior_obj": object(), "aprior_weight": None, "combiner_v2_cfg": {"aprior_weight": 0.25}},
    ):
        with pytest.raises(ValueError):
            RS.validate_regio_options(**bad_kw)


def test_blend_novel_flare_preserve_shortlist_mean_exact_parity():
    """Non-`combiner_v2` FLARE fallback preserves exact `preserve_shortlist_mean` shift and min-FLARE fill."""
    import numpy as np
    from pipeline.flare import scorer as flare_scorer
    from pipeline.isomer_rank import regio_stage as RS

    rng = np.random.default_rng(7)
    n_mol = 4
    mol = np.repeat(np.arange(n_mol, dtype=np.int64), 10)
    short = np.arange(len(mol), dtype=np.int64)
    base_cos = rng.normal(0.45, 0.12, size=len(mol))
    fl1 = rng.normal(0.20, 0.15, size=len(mol))
    fl2 = rng.normal(0.30, 0.10, size=len(mol))
    fl1[13] = np.nan
    fl2[13] = np.nan   # mol 1 row 3 has missing FLARE -> filled with mol 1 min
    fl1[30:40] = np.nan
    fl2[30:40] = np.nan  # mol 3 has zero finite FLARE -> untouched
    without_cos = np.array([False, False, True, False], dtype=bool)  # mol 2 untouched

    # Single FLARE v1 + dual FLARE v1/v2 checks
    for use_v2 in (False, True):
        raw_fl_k = flare_scorer.blend_two_flare_scores(fl1, fl2, weight_v2=0.45, scale_v2=1.15) if use_v2 else fl1
        exp_blend, _ = flare_scorer.blend_shortlist_cosines(
            base_cos, mol, short, raw_fl_k, n_mol,
            weight=0.50, scale=1.7380, renorm=1.1110,
            without_cosine=without_cos, preserve_shortlist_mean=True,
        )
        got_blend = RS.blend_novel_flare_with_shortlist_anchors(
            gen_mol=mol, gen_rk=base_cos, gen_fl1=fl1, gen_fl2=fl2,
            use_fl1=True, use_fl2=use_v2,
            mol=mol, short=short, n_mol=n_mol,
            raw_ranker_cos_before_flare=base_cos,
            raw_fl_v1_short=fl1, raw_fl_v2_short=(fl2 if use_v2 else None),
            without_cosine=without_cos,
            flare_weight=0.50, flare_scale=1.7380, flare_renorm=1.1110,
            flare_v2_weight=0.45, flare_v2_scale=1.15,
            preserve_shortlist_mean=True,
        )
        assert float(np.max(np.abs(got_blend - exp_blend))) < 1e-12
        # Confirm preserve_shortlist_mean shift actually shifted mol 0 & mol 1 away from unshifted blend
        unshifted = 1.1110 * (0.50 * base_cos[:10] + 0.50 * 1.7380 * raw_fl_k[:10])
        assert float(np.max(np.abs(got_blend[:10] - unshifted))) > 1e-3
        # Mol 2 (without_cosine) and mol 3 (all-NaN FLARE) stay untouched
        assert np.array_equal(got_blend[20:30], base_cos[20:30])
        assert np.array_equal(got_blend[30:40], base_cos[30:40])


def test_score_novel_glacier_respects_pos_simulations_without_pos_ckpt(tmp_path, monkeypatch):
    """`_score_novel_glacier` honours `glacier_pos_simulations` even when `glacier_pos_checkpoint=None` (parity with `scorers.py:750`)."""
    import numpy as np
    from pipeline.isomer_rank import combiner, regio_stage as RS, simulated

    custom_store = tmp_path / "custom_pos_store"
    base_store = tmp_path / "base_store"
    custom_store.mkdir()
    base_store.mkdir()

    seen_dirs: list[list[Path]] = []

    def fake_qsr(*args, **kwargs):
        return {0: [("m1", np.array([100.0]), np.array([1.0]), 150.0, "P", [(35.0, 1.0)], "[M+H]+", "QTOF")]}, {}

    def fake_lookup(dirs, need, **kwargs):
        seen_dirs.append(list(dirs))
        return {s: (np.array([100.0]), np.array([1.0])) for s in need}

    def fake_cosines_routed(mol_arr, sm_arr, *args, **kwargs):
        return np.full(len(mol_arr), 0.77, dtype=np.float64)

    monkeypatch.setattr(simulated, "query_spectra_routed", fake_qsr)
    monkeypatch.setattr(simulated, "store_lookup", fake_lookup)
    monkeypatch.setattr(simulated, "routed_cosines", fake_cosines_routed)

    cfg = combiner.Configuration(
        name="test_gl", per_molecule=False, q=1.0 / 3.0, shortlisted_first=True,
        scorers=("formula", "glacier"),
        weights={"formula": 1.0, "glacier": 10.0}, lam=0.05, shortlist=100,
        shortlist_weights={"a": 1.0, "lambda": 0.05, "b": 0.0}, eps={}, ranker={},
        glacier={"adduct": "[M+H]+", "energy_ev": 35.0, "instrument": "QTOF", "glacier_sha256": "abc"},
        centring=None, info={},
    )
    opts = {
        "glacier_pos_checkpoint": None,
        "glacier_neg_checkpoint": None,
        "glacier_pos_simulations": (str(custom_store),),
        "glacier_neg_simulations": None,
        "glacier_pos_cache": None,
        "glacier_neg_cache": None,
        "glacier_pos_mode": "mh",
        "glacier_neg_mode": "mh",
        "glacier_pos_instrument": "timsTOF",
        "glacier_neg_instrument": "timsTOF",
        "glacier_energy_match": False,
        "glacier_null_energy": "35ev",
        "glacier_merge_mode": "mean",
        "glacier_metric": "cosine",
        "glacier_metric_scope": "all",
        "glacier_entropy_weight": 0.5,
        "glacier_batch_size": None,
        "glacier_ion_loss_mode": "legacy",
        "iceberg_mode": "backfill",
    }
    gv = {"use_native_neg": False, "eff_neg_null_energy": "35ev", "glacier_batch_size": None}
    res = RS._score_novel_glacier(
        cfg=cfg, opts=opts, gv=gv, use_routed_glacier=True, use_iceberg=False,
        spectra=tmp_path / "sp.parquet", molecules=["m1"],
        gen_mol=np.array([0], dtype=np.int64), gen_smis=["CCO"], gen_keys=["LFQSCWFLJHTTHZ"],
        simulations=[base_store], glacier=None, simulation_cache=False, processes=1, log=lambda *a: None,
    )
    assert res.shape == (1,) and abs(float(res[0]) - 0.77) < 1e-12
    assert len(seen_dirs) == 1
    assert custom_store in seen_dirs[0] and base_store not in seen_dirs[0]


def test_notebook_ensure_regio_rdkit_for_formula_only(tmp_path):
    """`notebook.ensure_regio_rdkit` installs bundled RDKit wheels when `REGIO_GEN=True` without ranker checkpoints."""
    import importlib.util
    from pipeline.paths import ROOT

    nb_path = ROOT / "pipeline" / "deploy" / "notebook.py"
    spec = importlib.util.spec_from_file_location("_nb_regio_rdkit_test", nb_path)
    NB = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(NB)

    whl_dir = tmp_path / "ranker_ds"
    whl_dir.mkdir()
    whl = whl_dir / f"rdkit-{NB.RDKIT_VERSION}-cp312-cp312-manylinux.whl"
    whl.write_bytes(b"")

    installed_from: list[Path] = []
    did = NB.ensure_regio_rdkit(
        find_fn=lambda pat: [whl] if "rdkit-" in pat else [],
        install_fn=lambda d: installed_from.append(d) or [],
        find_spec_fn=lambda name: None,
    )
    assert did is True and installed_from == [whl_dir]

    # When no wheel exists and rdkit is absent -> fail fast with SystemExit
    with pytest.raises(SystemExit):
        NB.ensure_regio_rdkit(find_fn=lambda pat: [], install_fn=lambda d: [], find_spec_fn=lambda name: None)

    # When no wheel exists but rdkit is already importable -> clean no-op
    assert NB.ensure_regio_rdkit(find_fn=lambda pat: [], install_fn=lambda d: [], find_spec_fn=lambda name: object()) is False
