"""Opt-in composition must reproduce the tested chemistry and preserve shallow lists."""
import pytest
from rdkit import Chem
from rdkit.Chem import Descriptors

from predict.class3.channel import Channel
from predict.class3.generate import EditTable
from rankers.class3_round10.generators import extended_table
from tests.test_class3 import _toy_model


def test_exchange_table_matches_experimental_mass_lookup():
    old = extended_table("conjugate_exchange")
    new = EditTable(combinations="conjugate_exchange")
    assert set(old.combos) == set(new.combos)
    assert len(new.combos) > len(EditTable().combos)
    for delta in set(old.combo_mass):
        assert new.match(delta, .001) == old.match(delta, .001)
    with pytest.raises(ValueError):
        EditTable(combinations="unknown")


@pytest.mark.parametrize("exchange", [False, True])
def test_empty_fallback_preserves_nonempty_shallow_generation(tmp_path, exchange):
    cfg = {"model": str(_toy_model(tmp_path / "model.json")), "slots": [2, 5, 10], "threshold": .02,
           "edit_combinations": "conjugate_exchange" if exchange else "standard"}
    base = Channel(cfg)
    fallback = Channel({**cfg, "relative_selection": "mass_feasible_if_empty"})
    smi = {"first": "c1ccccc1"} | {f"bad{i}": "[Na+]" for i in range(99)} | {"deep": "Oc1ccccc1"}
    an = {k: (.7, .6, .7, 0.) for k in smi}
    mass = Descriptors.ExactMolWt(Chem.MolFromSmiles("Cc1ccccc1"))
    cs = base.candidates(dict(list(an.items())[:100]), smi.get, mass)
    assert cs
    assert fallback.candidates(an, smi.get, mass) == cs
    assert list(fallback.feature_analogues(an, cs)) == list(an)[:100]
    # Move the useful source past the shallow window: fallback now rescues it,
    # preserving its actual spectral rank rather than inventing a top-20 rank.
    smi = {f"bad{i}": "[Na+]" for i in range(100)} | {"deep": "c1ccccc1"}
    an = {k: (.7, .6, .7, 0.) for k in smi}
    assert not base.candidates(dict(list(an.items())[:100]), smi.get, mass)
    cs = fallback.candidates(an, smi.get, mass)
    assert any(c.smiles == "Cc1ccccc1" for c in cs)
    assert all(p[0] == 101 for c in cs for p in c.provenance)
