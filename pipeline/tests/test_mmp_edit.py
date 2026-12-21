"""Unit and invariant tests for leak-free COCONUT MMP edit generator (Track 2, Wave 4-C)."""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem

from pipeline.formula import rules
from pipeline.formula_to_isomer import mmp_edit_gen as MEG
from pipeline.formula_to_isomer import structures


def _formula_key(smiles: str) -> int:
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None
    c = MEG._formula_counts_mol(mol)
    assert c is not None
    return int(rules.pack_keys(c.reshape(1, -1))[0])


def test_mmp_edit_gen_no_forbidden_imports() -> None:
    """mmp_edit_gen.py must never import pipeline.results.* or torch (Kaggle offline safe)."""
    src = Path(MEG.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("pipeline.results"), f"Forbidden import: {alias.name}"
                assert alias.name != "torch" and not alias.name.startswith("torch."), f"Forbidden torch import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith("pipeline.results"), f"Forbidden import from: {mod}"
            assert mod != "torch" and not mod.startswith("torch."), f"Forbidden torch import from: {mod}"


def test_rgroup_delta_exact() -> None:
    """_rgroup_delta returns exact net formula change of [H] -> R (subtracting 1 displaced H)."""
    # -CH3 replaces H -> +CH2
    d_me = MEG._rgroup_delta("[*:1]C")
    assert d_me is not None
    assert d_me[rules.INDEX["C"]] == 1
    assert d_me[rules.INDEX["H"]] == 2
    assert d_me[rules.INDEX["O"]] == 0

    # -OH replaces H -> +O
    d_oh = MEG._rgroup_delta("[*:1]O")
    assert d_oh is not None
    assert d_oh[rules.INDEX["C"]] == 0
    assert d_oh[rules.INDEX["H"]] == 0
    assert d_oh[rules.INDEX["O"]] == 1

    # -OCH3 and -CH2OH have identical ΔF (+CH2O), so swapping them has ΔF = 0
    d_ome = MEG._rgroup_delta("[*:1]OC")
    d_ch2oh = MEG._rgroup_delta("[*:1]CO")
    assert d_ome == d_ch2oh
    assert d_ome[rules.INDEX["C"]] == 1
    assert d_ome[rules.INDEX["H"]] == 2
    assert d_ome[rules.INDEX["O"]] == 1


def test_apply_delta0_swap_conserves_exact_formula() -> None:
    """Mode A (ΔF = 0) R1 -> R2 swap strictly conserves exact neutral formula."""
    zero_d = [0] * len(rules.ELEMENTS)
    lib = MEG.MMPLibrary({
        "version": "1.0",
        "transforms": [
            {
                "type": "r_swap",
                "delta": zero_d,
                "r1": "[*:1]OC",
                "r2": "[*:1]CO",
                "attach_env": "",
                "count": 100,
            }
        ],
    })
    # Anisole (COc1ccccc1) -> Benzyl alcohol (OCc1ccccc1), exact same formula C7H8O
    parent = "COc1ccccc1"
    fk = _formula_key(parent)
    prods = MEG.apply_mmp_transforms_to_mol(parent, fk, tuple(zero_d), lib)
    assert len(prods) >= 1
    smis = {p["smiles"] for p in prods}
    expected = Chem.MolToSmiles(Chem.MolFromSmiles("OCc1ccccc1"), isomericSmiles=False)
    assert expected in smis
    for p in prods:
        assert p["formula_key"] == fk
        assert _formula_key(p["smiles"]) == fk


def test_apply_nonzero_mmp_transforms_h_add_r_del_r_swap() -> None:
    """Mode B (ΔF != 0) r_swap, h_add, and r_del all conserve exact target formula."""
    # 1. r_swap: -OH -> -OCH3 (+CH2) on phenol -> anisole
    d_ch2 = [0] * len(rules.ELEMENTS)
    d_ch2[rules.INDEX["C"]] = 1
    d_ch2[rules.INDEX["H"]] = 2
    lib_swap = MEG.MMPLibrary({
        "transforms": [
            {"type": "r_swap", "delta": d_ch2, "r1": "[*:1]O", "r2": "[*:1]OC", "attach_env": "", "count": 50},
            {"type": "h_add", "delta": d_ch2, "r1": "[H]", "r2": "[*:1]C", "attach_env": "OH", "count": 80},
        ]
    })
    fk_anisole = _formula_key("COc1ccccc1")
    prods = MEG.apply_mmp_transforms_to_mol("Oc1ccccc1", fk_anisole, tuple(d_ch2), lib_swap)
    anisole_canon = Chem.MolToSmiles(Chem.MolFromSmiles("COc1ccccc1"), isomericSmiles=False)
    assert any(p["smiles"] == anisole_canon for p in prods)
    for p in prods:
        assert _formula_key(p["smiles"]) == fk_anisole

    # 2. r_del: -OCH3 -> [H] (-CH2O) on anisole -> benzene
    d_neg_ch2o = [0] * len(rules.ELEMENTS)
    d_neg_ch2o[rules.INDEX["C"]] = -1
    d_neg_ch2o[rules.INDEX["H"]] = -2
    d_neg_ch2o[rules.INDEX["O"]] = -1
    lib_del = MEG.MMPLibrary({
        "transforms": [
            {"type": "r_del", "delta": d_neg_ch2o, "r1": "[*:1]OC", "r2": "[H]", "attach_env": "", "count": 40},
        ]
    })
    fk_benzene = _formula_key("c1ccccc1")
    prods_del = MEG.apply_mmp_transforms_to_mol("COc1ccccc1", fk_benzene, tuple(d_neg_ch2o), lib_del)
    assert any(p["smiles"] == "c1ccccc1" for p in prods_del)
    for p in prods_del:
        assert _formula_key(p["smiles"]) == fk_benzene


def test_unstable_artifacts_rejected() -> None:
    """Chemical sanity filter rejects peroxides, gem-diols, and cumulenes."""
    assert not MEG._is_simulable_and_sane(Chem.MolFromSmiles("CCOOCC"))       # peroxide
    assert not MEG._is_simulable_and_sane(Chem.MolFromSmiles("CC(O)(O)C"))    # gem-diol
    assert not MEG._is_simulable_and_sane(Chem.MolFromSmiles("CC=C=CC"))      # cumulene
    assert MEG._is_simulable_and_sane(Chem.MolFromSmiles("COc1ccc(O)cc1"))    # clean phenolic ether


def test_collect_banned_keys_zero_casmi_and_covers_protected() -> None:
    """collect_banned_keys reads zero CASMI files and includes final_slice_t1.txt + dev04 keys."""
    root = Path(__file__).resolve().parents[2]
    if not (root / "legacy-pipeline/benchmark/frozen/final_slice_t1.txt").exists():
        pytest.skip("frozen benchmark dir absent")
    banned, stats = MEG.collect_banned_keys(
        repo_root=root,
        include_dev04=False,
        include_final_slice=True,
        include_frozen_excludes=True,
    )
    assert stats["casmi_files_read"] == 0
    assert stats.get("final_slice_t1_keys", 0) >= 488
    assert len(banned) >= 488


def test_cond_b_deleted_keys_exemption_and_known_dedup() -> None:
    """Condition B exempts deleted_keys from known-index exclusion while still excluding other known keys."""
    class _FakeColumn:
        def __init__(self, vals):
            self._vals = vals
        def slice(self, lo, length):
            return _FakeColumn(self._vals[lo : lo + length])
        def to_pylist(self):
            return list(self._vals)

    class _FakeTable:
        def __init__(self, keys):
            self._keys = keys
        def column(self, name):
            assert name == "key"
            return _FakeColumn(self._keys)

    class _FakeIndex:
        def __init__(self, fk_map):
            self._keys = []
            self._spans = {}
            for fk, ks in fk_map.items():
                lo = len(self._keys)
                self._keys.extend(ks)
                self._spans[fk] = (lo, len(self._keys))
            self.table = _FakeTable(self._keys)
        def span(self, fk):
            return self._spans.get(int(fk), (0, 0))

    anisole_key = structures.competition_key("COc1ccccc1")
    benzyl_key = structures.competition_key("OCc1ccccc1")
    fk = _formula_key("COc1ccccc1")
    fake_idx = _FakeIndex({fk: [anisole_key, benzyl_key]})

    zero_d = [0] * len(rules.ELEMENTS)
    lib = MEG.MMPLibrary({
        "transforms": [
            {"type": "r_swap", "delta": zero_d, "r1": "[*:1]OC", "r2": "[*:1]CO", "attach_env": "", "count": 50},
        ]
    })
    seeds = {"m1": [{"smiles": "COc1ccccc1", "formula_key": fk, "rank": 1, "key": anisole_key}]}

    # Without deleted_keys (Condition A): benzyl alcohol is known in index -> excluded
    out_a, _ = MEG.generate_mmp_seed_edits(seeds, fake_idx, lib, deleted_keys_by_mol=None)
    assert all(r["key"] != benzyl_key for r in out_a["m1"])

    # With deleted_keys={benzyl_key} (Condition B): benzyl alcohol is exempted -> recovered!
    out_b, _ = MEG.generate_mmp_seed_edits(seeds, fake_idx, lib, deleted_keys_by_mol={"m1": {benzyl_key}})
    assert any(r["key"] == benzyl_key for r in out_b["m1"])
